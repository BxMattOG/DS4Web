import assert from "node:assert/strict";
import { test } from "node:test";
import { createGemmaWeightStream } from "./gemma4-stream.js";
import { createWeightCache, weightUploadWindow } from "./weight-cache.js";

globalThis.GPUBufferUsage ??= { STORAGE: 128, COPY_DST: 8 };

function fixture({ gpuLimit = 0, ramLimit = 0, signal, measureRam, streamWindowBytes = 16 } = {}) {
    const buffers = [], fences = [], reads = [], submissions = [];
    const make = (size) => {
        const buffer = { data: new Uint8Array(size), destroy() { this.destroyed = true; },
            getMappedRange() { return this.data.buffer; }, unmap() {} };
        buffers.push(buffer);
        return buffer;
    };
    const device = {
        limits: { minStorageBufferOffsetAlignment: 8, maxBufferSize: 64 },
        pushErrorScope() {}, async popErrorScope() { return null; },
        createBuffer: ({ size }) => make(size),
        queue: {
            writeBuffer(buffer, offset, data, start = 0, size = data.byteLength) {
                assert.equal(offset % 4, 0);
                assert.equal(size % 4, 0);
                buffer.data.set(data.subarray(start, start + size), offset);
            },
            onSubmittedWorkDone() {
                const fence = Promise.withResolvers();
                fences.push(fence);
                return fence.promise;
            },
        },
    };
    const plan = {
        tile: 2, rows: 13, stride: 3, tiles: 7,
        tensor: { name: "output.weight", readRows(row, count) {
            reads.push([row, count]);
            return Uint8Array.from({ length: 3 * count }, (_, i) => row * 3 + i + 1);
        } },
    };
    const cache = createWeightCache(device, { gpuLimit, ramLimit, reserve: 10 }, { signal, measureRam, streamWindowBytes });
    const create = (plans = [plan], limit, depth) => createGemmaWeightStream(device, cache, plans, signal, make, limit, depth);
    function command(first, last, binding) {
        for (let i = first; i < last; i++) {
            const { buffer, offset, size } = binding(i);
            assert.equal(offset % 8, 0);
            const bytes = Math.min(6, 39 - 6 * i);
            const expected = Uint8Array.from({ length: Math.ceil(bytes / 4) * 4 }, (_, j) => j < bytes ? 6 * i + j + 1 : 0);
            assert.equal(size, expected.length);
            assert.deepEqual(buffer.data.slice(offset, offset + size), expected);
        }
        submissions.push([first, last]);
    }
    return { create, cache, device, plan, command, buffers, reads, submissions, fences };
}

test("two bounded slots overlap reads and submissions without overwriting an in-flight buffer", async () => {
    const { create, cache, plan, command, buffers, reads, submissions, fences } = fixture();
    const stream = create();
    assert.equal(await stream.submit(plan, 0, (...args) => {
        assert.deepEqual(reads, [[0, 4], [4, 4]]); // The next read began before submission.
        command(...args);
    }), 2);
    assert.equal(await stream.submit(plan, 2, command), 4);
    const original = buffers[0].data.slice();
    const third = stream.submit(plan, 4, command);
    await new Promise(setImmediate);
    assert.deepEqual(reads, [[0, 4], [4, 4], [8, 4], [12, 1]]);
    assert.equal(submissions.length, 2);
    assert.deepEqual(buffers[0].data, original);
    fences[0].resolve();
    assert.equal(await third, 6);
    // The third window can run before the second fence, and the short tail
    // must not expose the old contents of the reused slot to the shader.
    fences[1].resolve();
    assert.equal(await stream.submit(plan, 6, command), 7);
    fences[2].resolve();
    assert.deepEqual(buffers.map((b) => b.data.length), [16, 16]);
    assert.deepEqual(submissions, [[0, 2], [2, 4], [4, 6], [6, 7]]);
    const { streamBytes, streamWindows, streamWaits, fileBytes, gpuBytes } = cache.stats();
    assert.deepEqual([streamBytes, streamWindows, streamWaits, fileBytes, gpuBytes], [39, 4, 1, 39, 0]);
});

test("grouped uploads keep two buffers and wait before exceeding the selected depth", async () => {
    for (const depth of [2, 4, 6]) {
        const { create, cache, plan, command, buffers, submissions, fences } = fixture({ streamWindowBytes: 8 });
        const stream = create([plan], 8, depth);
        for (let i = 0; i < depth; i++) assert.equal(await stream.submit(plan, i, command), i + 1);
        assert.equal(fences.length, 2);
        for (let i = depth; i < plan.tiles; i++) {
            const pending = stream.submit(plan, i, command);
            const group = depth / 2;
            if (i % group === 0) {
                await new Promise(setImmediate);
                assert.equal(submissions.length, i);
                fences[i / group - 2].resolve();
            }
            assert.equal(await pending, i + 1);
        }
        for (const fence of fences) fence.resolve();
        const { streamFences, streamWindows, streamWaits, streamBytes } = cache.stats();
        const checkpoints = Math.floor((plan.tiles - 1) / (depth / 2));
        assert.equal(streamFences, fences.length);
        assert.deepEqual([streamWindows, streamBytes, streamFences, streamWaits], [7, 39, checkpoints, checkpoints - 1]);
        assert.deepEqual(buffers.map((b) => b.data.length), [8, 8]);
    }
    const { create } = fixture();
    for (const depth of [0, 3, 5, 8, Infinity, NaN]) assert.throws(() => create(undefined, 8, depth), /stream depth/);
});

test("a failed first staging allocation is eligible for the tile fallback", async () => {
    const { device, cache, plan, command } = fixture();
    const fail = () => { throw new Error("allocation failed"); };
    for (const depth of [2, 4, 6]) {
        const stream = createGemmaWeightStream(device, cache, [plan], undefined, fail, 8, depth);
        assert.equal(stream.used, false);
        await assert.rejects(stream.submit(plan, 0, command), /allocation failed/);
        assert.equal(stream.used, true);
        assert.equal(cache.stats().streamWindows, 0);
    }
});

test("a grouped fence rejection or abort prevents submitting the next group", async () => {
    for (const abort of [true, false]) {
        const controller = new AbortController();
        const { create, plan, command, fences, submissions } = fixture({ signal: controller.signal, streamWindowBytes: 8 });
        const stream = create([plan], 8, 4);
        for (let i = 0; i < 4; i++) await stream.submit(plan, i, command);
        const waiting = stream.submit(plan, 4, command);
        await new Promise(setImmediate);
        if (abort) {
            controller.abort();
            fences[0].resolve();
            await assert.rejects(waiting, { name: "AbortError" });
        } else {
            fences[0].reject(new Error("lost device"));
            await assert.rejects(waiting, /lost device/);
        }
        fences[1].resolve();
        assert.equal(submissions.length, 4);
    }
});

test("GPU admission, dense hits and a small cacheable tail take precedence over streaming", async () => {
    const { create, cache, plan, command, reads } = fixture({ gpuLimit: 12, ramLimit: 12 });
    const stream = create();
    assert.equal(await stream.submit(plan, 0, command), 0);
    await cache.use(plan.tensor, 0, 2, 6, () => {});
    assert.equal(await stream.submit(plan, 0, command), 0);
    assert.equal(await stream.submit(plan, 2, command), 4);
    assert.equal(await stream.submit(plan, 4, command), 6);
    assert.equal(await stream.submit(plan, 6, command), 6);
    assert.deepEqual(reads, [[0, 2], [4, 4], [8, 4]]);
    assert.deepEqual([cache.stats().gpuBytes, cache.stats().ramBytes], [8, 12]);
    await cache.use(plan.tensor, 12, 1, 3, () => {});
    assert.equal(cache.stats().gpuBytes, 12);
    assert.equal(cache.stats().gpuHits, 0);
});

test("a partial RAM hit splits file reads and owns only its tile bytes", async () => {
    const { create, cache, plan, command, reads } = fixture({ ramLimit: 6 });
    await create().submit(plan, 0, command);
    await cache.use(plan.tensor, 0, 2, 6, (data) => assert.equal(data.buffer.byteLength, 6));
    const stream = create();
    assert.equal(await stream.submit(plan, 0, command), 1);
    assert.equal(await stream.submit(plan, 1, command), 3);
    assert.deepEqual(reads, [[0, 4], [4, 4], [2, 4], [6, 4]]);
    assert.equal(cache.stats().ramBytes, 6);
    assert.equal(cache.stats().ramHits, 12);
});

test("read failures, aborts and fence errors cannot submit a stale window", async () => {
    for (const reason of ["short", "read", "abort", "fence"]) {
        const controller = new AbortController();
        const { create, plan, command, fences, submissions } = fixture({ signal: controller.signal });
        const stream = create(), read = plan.tensor.readRows;
        plan.tensor.readRows = (start, count) => {
            if (start === 4 && reason === "short") return new Uint8Array(2);
            if (start === 4 && reason === "read") throw new Error("file changed");
            return read(start, count);
        };
        await stream.submit(plan, 0, command);
        if (reason === "abort" || reason === "fence") {
            await stream.submit(plan, 2, command);
            const waiting = stream.submit(plan, 4, command);
            await new Promise(setImmediate);
            if (reason === "abort") {
                controller.abort();
                fences[0].resolve();
                await assert.rejects(waiting, { name: "AbortError" });
            } else {
                fences[0].reject(new Error("lost device"));
                await assert.rejects(waiting, /lost device/);
            }
            assert.equal(submissions.length, 2);
        } else {
            await assert.rejects(stream.submit(plan, 2, command), reason === "read" ? /file changed/ : /Truncated/);
            assert.equal(submissions.length, 1);
        }
    }
});

test("memory pressure retires read-ahead and disabled streams stay on the ordinary tile path", async (t) => {
    let now = 0;
    t.mock.method(performance, "now", () => now);
    const { create, cache, plan, command, submissions } = fixture({ ramLimit: 32, measureRam: async () => 0 });
    const stream = create();
    await stream.submit(plan, 0, command);
    now = 3000;
    assert.equal(await stream.submit(plan, 2, command), 2);
    assert.ok(cache.stats().ramReduced);
    assert.equal(submissions.length, 1);
    assert.equal(create(), null);
    assert.equal(fixture({ streamWindowBytes: 0 }).create(), null);
    assert.equal(fixture({ streamWindowBytes: Infinity }).cache.stream.windowBytes, weightUploadWindow / 2);
    const gpu = fixture();
    gpu.cache.stream.disable();
    assert.equal(gpu.create(), null);
    assert.ok(gpu.cache.stats().streamReduced);
});

test("read-ahead crosses projections but stops before cacheable or routed weights", async () => {
    const { create, plan, command, reads, cache } = fixture();
    const first = { ...plan, rows: 4, tiles: 2 };
    const second = { ...first, tensor: { ...plan.tensor, name: "ffn_down.weight" } };
    const expert = { ...first, tensor: { ...plan.tensor, name: "blk.3.ffn_down_exps.weight" } };
    const stream = create([first, second, expert]);
    await stream.submit(first, 0, (...args) => {
        assert.deepEqual(reads, [[0, 4], [0, 4]]);
        command(...args);
    });
    await stream.submit(second, 0, command);
    assert.equal(await stream.submit(expert, 0, command), 0);
    assert.equal(cache.stats().fileBytes, 24);

    const cold = fixture({ gpuLimit: 14 });
    const ticket = cold.cache.prefetchColdDense(cold.plan, 0, 1);
    assert.equal(ticket.paddedBytes, 8);
    assert.equal(cold.cache.prefetchColdDense(cold.plan, 1, 2, ticket.paddedBytes), null);
    assert.deepEqual(cold.reads, [[0, 2]]);
});

test("benchmark stream limits reduce slot size without changing the underlying cache", async () => {
    const { create, cache, plan, command, buffers, fences } = fixture();
    assert.equal(create([plan], 0), null);
    const stream = create([plan], 8);
    assert.equal(await stream.submit(plan, 0, command), 1);
    assert.equal(buffers[0].data.length, 8);
    assert.equal(cache.stream.windowBytes, 16);
    fences[0].resolve();
});
