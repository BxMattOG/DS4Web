import assert from "node:assert/strict";
import { test } from "node:test";
import { loadModel } from "./flash-weights.js";
import { createGemmaHistory } from "./gemma4-attention.js";
import { generateGemma } from "./gemma4-engine.js";
import { makeGemmaFixture } from "./gemma4-fixture.js";
import { bindGemmaPrefillKv, createGemmaPrefillKv } from "./gemma4-prefill.js";

globalThis.GPUBufferUsage ??= { STORAGE: 1, COPY_SRC: 2, COPY_DST: 4 };

function mockDevice() {
    const buffers = [], uploads = [];
    function make(size) {
        const data = new Float32Array(size / 4);
        return { data, size, destroyed: false, destroy() { this.destroyed = true; } };
    }
    const device = {
        limits: { maxBufferSize: 256 * 1024 ** 2, maxStorageBufferBindingSize: 128 * 1024 ** 2 },
        createBuffer({ size }) {
            const buffer = make(size);
            buffers.push(buffer);
            return buffer;
        },
        queue: { writeBuffer(buffer, offset, data) {
            assert.ok(!buffer.destroyed);
            buffer.data.set(data, offset / 4);
            uploads.push(data.byteLength);
        } },
    };
    return { device, make, buffers, uploads };
}

function geometry(history, batch) {
    const { end, stride, window } = history;
    const first = window ? Math.max(0, end + 1 - window) : 0;
    return { first, end, history, stride, window, kvBytes: (end + batch - first) * stride * 4,
        historyBytes: batch * stride * 4 };
}

function append(history, count) {
    for (let i = 0; i < count; i++) {
        const pos = history.end;
        history.append(pos, [pos + 1], [-pos - 1]);
    }
    history.commit(history.end);
}

test("sliding prefill retains the earliest query's window and reads new rows in order across wraps", () => {
    const { device, make, buffers, uploads } = mockDevice();
    const history = createGemmaHistory(1, 1, 11);
    const retained = createGemmaPrefillKv(device, 410, 13);
    append(history, 125); // Restore a prefix that crosses a host page boundary on the first append.
    let wraps = 0;
    for (const batch of [9, 13, 11, 8, ...Array(18).fill(13), 10]) {
        const g = geometry(history, batch);
        const binding = bindGemmaPrefillKv(device, g, make, retained);
        const { buffer, slot, base } = binding;
        const rows = buffer.size / 8;
        assert.equal(rows, 11 - 1 + 13);
        assert.equal(slot, (g.end - base) % rows);
        // Dispatch writes every new KV before attention reads any of the old rows.
        for (let i = 0; i < batch; i++) {
            const x = g.end + i + 1;
            buffer.data.set([x, -x], ((slot + i) % rows) * 2);
        }
        for (let pos = g.first; pos < g.end + batch; pos++) {
            assert.ok(pos >= base && pos - base < 2 * rows);
            assert.equal(buffer.data[((pos - base) % rows) * 2], pos + 1);
        }
        const target = make(g.historyBytes + 16);
        const encoder = { copyBufferToBuffer(source, from, dest, to, bytes) {
            if (from === 0 && to !== 16) wraps++;
            dest.data.set(source.data.subarray(from / 4, (from + bytes) / 4), to / 4);
        } };
        binding.read(encoder, target, 16);
        const expected = Array.from({ length: batch }, (_, i) => [g.end + i + 1, -g.end - i - 1]).flat();
        assert.deepEqual([...target.data.subarray(4)], expected);
        binding.commit();
        append(history, batch);
    }
    assert.equal(history.end, 410);
    assert.ok(wraps > 3);
    assert.equal(buffers.length, 1);
    assert.deepEqual(uploads, [10 * 8]);
    assert.equal(retained.release().peakBytes, 23 * 8);
    assert.ok(buffers[0].destroyed);
});

test("global KV is seeded once across host pages and reseeded after a non-fused gap", () => {
    const { device, make, uploads, buffers } = mockDevice();
    const history = createGemmaHistory(1, 1, 0);
    const retained = createGemmaPrefillKv(device, 280, 32);
    append(history, 160);
    for (const end of [160, 192, 232, 264]) {
        if (history.end < end) append(history, end - history.end);
        const batch = Math.min(32, 280 - end);
        const binding = bindGemmaPrefillKv(device, geometry(history, batch), make, retained);
        assert.equal(binding.base, 0);
        assert.equal(binding.slot, end);
        binding.commit();
        append(history, batch);
    }
    assert.deepEqual(uploads, [128 * 8, 32 * 8, 128 * 8, 104 * 8]);
    assert.equal(buffers.length, 1);
    assert.deepEqual(retained.release(), {
        uploadedBytes: (160 + 232) * 8, reusedBytes: (192 + 264) * 8, peakBytes: 280 * 8,
    });
});

test("separate histories, skipped commits and memory pressure all preserve a host fallback", () => {
    const { device, make, buffers, uploads } = mockDevice();
    const a = createGemmaHistory(1, 1, 0), b = createGemmaHistory(1, 1, 0);
    const retained = createGemmaPrefillKv(device, 128, 16, 128 * 8);
    const bind = (h) => bindGemmaPrefillKv(device, geometry(h, 16), make, retained);
    const initial = bind(a); // No commit after a failed submission.
    append(a, 16);
    append(b, 16);
    const retry = bind(a);
    assert.equal(retry.buffer, initial.buffer);
    retry.commit();
    assert.notEqual(bind(b).buffer, initial.buffer);
    assert.equal(retained.bytes, 128 * 8);
    assert.deepEqual(uploads, [128, 128]);
    append(a, 16);
    retained.release();
    assert.equal(retained.bytes, 0);
    assert.ok(buffers[0].destroyed);
    assert.notEqual(bind(a).buffer, initial.buffer);
    assert.deepEqual(uploads, [128, 128, 256]);
    assert.equal(buffers.length, 1);
    assert.equal(retained.release().reusedBytes, 0);
});

test("slab sizes respect the prompt, binding, per-layer and total budgets", () => {
    const allocated = [];
    const device = {
        limits: { maxBufferSize: 256 * 1024 ** 2, maxStorageBufferBindingSize: 128 * 1024 ** 2 },
        createBuffer({ size }) { allocated.push(size); return { destroy() {} }; },
    };
    const global = () => geometry(createGemmaHistory(512, 1, 0), 32);
    const retained = createGemmaPrefillKv(device, 16384, 32);
    for (let i = 0; i < 32; i++) assert.ok(retained.acquire(global(), 1));
    assert.equal(retained.acquire(global(), 1), null);
    assert.equal(retained.release().peakBytes, 1024 ** 3);
    assert.ok(allocated.every((size) => size === 32 * 1024 ** 2));
    device.limits.maxStorageBufferBindingSize = 1024 ** 2;
    const small = createGemmaPrefillKv(device, 4096, 32);
    assert.equal(small.acquire(global(), 1).rows, 256);
    small.release();
    const tail = createGemmaPrefillKv(device, 39, 32);
    assert.equal(tail.acquire(global(), 1), null);
    assert.equal(tail.release().peakBytes, 0);
});

test("global KV is released as soon as the next batch would exceed the binding limit", () => {
    const { device, make, buffers } = mockDevice();
    device.limits.maxStorageBufferBindingSize = 70 * 8;
    const retained = createGemmaPrefillKv(device, 4096, 32);
    const history = createGemmaHistory(1, 1, 0);
    bindGemmaPrefillKv(device, geometry(history, 32), make, retained).commit();
    assert.equal(retained.bytes, 70 * 8);
    append(history, 32);
    bindGemmaPrefillKv(device, geometry(history, 32), make, retained).commit();
    assert.equal(retained.bytes, 0);
    assert.ok(buffers[0].destroyed);
});

test("generation releases prefill buffers before scoring and on cancellation", async () => {
    const { file, shape } = makeGemmaFixture(), model = await loadModel(file, shape);
    for (const abort of [false, true]) {
        const control = new AbortController(), events = [];
        const run = generateGemma({
            beginGemmaPrefill(total, rows) { events.push([total, rows]); },
            releaseGemmaPrefillScratch() { events.push("release"); },
            gemmaMatvec(tensor, inputs) {
                if (tensor === model.head.tensor("token_embd")) events.push("head");
                return inputs.map(() => new Float32Array(tensor.rows));
            },
            gemmaAttention: (queries) => queries,
        }, model, {
            signal: control.signal, messages: [{ role: "user", content: "hello ".repeat(24) }], maxTokens: 1,
            onProgress({ stage, current }) {
                if (abort && stage === "prefill" && current > 32) control.abort();
            },
        });
        if (abort) await assert.rejects(run, { name: "AbortError" });
        else await run;
        assert.deepEqual(events, [[73, 32], "release", ...(abort ? [] : ["head"])]);
    }
});
