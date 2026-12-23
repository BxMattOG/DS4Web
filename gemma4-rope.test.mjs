import assert from "node:assert/strict";
import { test } from "node:test";
import { createGpuScratchPool } from "./gpu-dispatch.js";
import { loadModel } from "./flash-weights.js";
import { makeGemmaFixture } from "./gemma4-fixture.js";
import { createGemmaDecoder, gemmaFrequencies, gemmaRope } from "./gemma4-layer.js";
import { createGemmaRotationBuffers, createGemmaRotations, rotateGemmaRow } from "./gemma4-rope.js";
import { gemmaShape } from "./gemma4-weights.js";

globalThis.GPUBufferUsage ??= { STORAGE: 128, COPY_DST: 8 };

function direct(row, width, position, freq) {
    const out = row.slice();
    for (let head = 0; head < row.length; head += width) {
        for (let j = 0; j < width / 2; j++) {
            const x = head + j, y = x + width / 2;
            const angle = position * freq[j];
            out[x] = row[x] * Math.cos(angle) - row[y] * Math.sin(angle);
            out[y] = row[y] * Math.cos(angle) + row[x] * Math.sin(angle);
        }
    }
    return out;
}

test("RoPE preserves the original CPU rounding and packed WGSL layout for both 12B widths", async () => {
    const model = { shape: gemmaShape, head: { vector: () =>
        Float32Array.from({ length: 256 }, (_, i) => i % 3 ? 1e12 : 1) } };
    const tables = createGemmaRotations(), positions = [0, 511, 1024, 262143];
    for (const local of [false, true]) {
        const freq = await gemmaFrequencies(model, local), width = gemmaShape.widths[+local];
        const { data } = tables.get(freq, positions);
        const row = Float32Array.from({ length: width * 3 }, (_, i) => (i % 71 - 4.5) / 37);
        const packed = new Float32Array(data);
        for (const [i, position] of positions.entries()) {
            const expected = direct(row, width, position, freq);
            assert.deepEqual(rotateGemmaRow(row.slice(), width, data, i), expected);
            assert.deepEqual(gemmaRope(row.slice(), width, position, freq), expected);
            for (let j = 0; j < freq.length; j++) {
                const at = i * width + 2 * j;
                assert.equal(packed[at], Math.fround(Math.cos(position * freq[j])));
                assert.equal(packed[at + 1], Math.fround(Math.sin(position * freq[j])));
            }
        }
    }
});

test("phase reuse requires matching absolute positions and frequency identity", () => {
    const tables = createGemmaRotations(), positions = [512, 513, 514];
    const freq = Float64Array.of(1, 0.1);
    const first = tables.get(freq, positions);
    assert.equal(tables.get(freq, positions.slice()), first);
    assert.notEqual(tables.get(Float64Array.of(1, 0.2), positions), first);
    positions[1] = 514;
    const changed = tables.get(freq, positions);
    assert.notEqual(changed, first);
    assert.equal(changed.data[4], Math.cos(514));
    assert.deepEqual(first.batch, [512, 513, 514]);
    const tail = tables.get(freq, [512]);
    assert.equal(tail.data.length, 4);
    assert.equal(tables.get(freq, [0]).data[0], 1);
    const rewound = tables.get(freq, first.batch);
    assert.notEqual(rewound, first);
    assert.deepEqual(rewound.data, first.data);
    tables.clear();
    assert.notEqual(tables.get(freq, first.batch), rewound);
});

function mockGpu() {
    const writes = [], made = [];
    const device = {
        createBuffer(options) {
            const buffer = { ...options, mapState: "unmapped", destroyed: 0, destroy() { this.destroyed++; } };
            made.push(buffer);
            return buffer;
        },
        queue: { writeBuffer(buffer, offset, data) {
            assert.ok(data instanceof Float32Array);
            assert.equal(buffer.size, data.byteLength);
            assert.equal(offset, 0);
            writes.push(data);
        } },
    };
    const pool = createGpuScratchPool(device, 1024 ** 2);
    return { device, pool, writes, made, gpu: createGemmaRotationBuffers(device, pool) };
}

test("48 fused layers upload one buffer per schedule across groups and refresh them for the next batch", () => {
    const { gpu, pool, made, writes } = mockGpu(), tables = createGemmaRotations();
    const frequencies = gemmaShape.widths.map((width) => new Float64Array(width / 2).fill(0.01));
    for (const [batch, first] of [0, 96, 192].entries()) {
        const positions = Array.from({ length: batch === 2 ? 9 : 96 }, (_, i) => i + first);
        const buffers = new Set();
        for (let start = 0; start < gemmaShape.layers; start += 4) {
            const group = gemmaShape.sliding.slice(start, start + 4)
                .map((local) => tables.get(frequencies[+local], positions));
            const acquire = gpu.forBatch(group[0].batch);
            for (const table of group) buffers.add(acquire(table));
        }
        assert.equal(buffers.size, 2);
        assert.equal(writes.length, (batch + 1) * 2);
        assert.equal(writes.at(-1)[0], Math.fround(Math.cos(0.01 * first)));
        assert.equal(made.length, batch === 2 ? 4 : 2);
    }
    assert.equal(writes[0].byteLength + writes[1].byteLength, 288 * 1024);
    gpu.clear();
    pool.clear();
    assert.ok(made.every((buffer) => buffer.destroyed === 1));
});

test("a failed phase upload is released and a retry writes fresh data", () => {
    const { device, gpu, made, writes } = mockGpu();
    const table = createGemmaRotations().get(Float64Array.of(1), [1, 2]);
    const write = device.queue.writeBuffer;
    device.queue.writeBuffer = () => { throw new Error("failed upload"); };
    assert.throws(() => gpu.forBatch(table.batch)(table), /failed upload/);
    gpu.clear();
    assert.equal(made[0].destroyed, 1);
    device.queue.writeBuffer = write;
    const acquire = gpu.forBatch(table.batch);
    assert.notEqual(acquire(table), made[0]);
    assert.equal(writes.length, 1);
    const other = createGemmaRotations().get(Float64Array.of(1), [1, 2]);
    assert.throws(() => acquire(other), /Mixed Gemma positions/);
    gpu.clear();
});

test("paged Q and K and attempted fusion share two tables per 48-layer batch", async (t) => {
    const { file, shape } = makeGemmaFixture({ fullDepth: true }), model = await loadModel(file, shape);
    const seen = new Set();
    const decoder = createGemmaDecoder({
        async gemmaPrefillLayers(layers) {
            for (const layer of layers) seen.add((await layer.prepare().parameters)[0]);
            return null;
        },
        gemmaMatvec: (tensor, rows) => rows.map(() => new Float32Array(tensor.rows)),
        gemmaAttention: (queries) => queries,
    }, model);
    const cos = t.mock.method(Math, "cos"), sin = t.mock.method(Math, "sin");
    for (const [first, count] of [[0, 8], [8, 8], [16, 1]]) {
        const positions = Array.from({ length: count }, (_, i) => i + first);
        let rows = positions.map(() => new Float32Array(shape.embedding));
        for (const [i, layer] of model.layers.entries()) {
            await decoder.prefillGroup(rows, i, positions);
            rows = await decoder.block(layer, rows, i, positions, undefined, true);
        }
        decoder.commit(first + count);
    }
    assert.equal(seen.size, 4);
    const pairs = 17 * (shape.widths[0] + shape.widths[1]) / 2;
    assert.equal(cos.mock.callCount(), pairs);
    assert.equal(sin.mock.callCount(), pairs);
});
