import assert from "node:assert/strict";
import { test } from "node:test";
import { createGpuScratchPool, WebGpuMemoryError } from "./gpu-dispatch.js";
import { createWeightCache, planWeightCache } from "./weight-cache.js";

const gib = 1024 ** 3;

function source(name, size, marker) {
    return {
        name, reads: 0,
        readRows(start) {
            this.reads++;
            return new Uint8Array(size).fill(marker + start);
        },
    };
}

function gpu(t) {
    const original = Object.getOwnPropertyDescriptor(globalThis, "GPUBufferUsage");
    Object.defineProperty(globalThis, "GPUBufferUsage", { configurable: true, value: { STORAGE: 128 } });
    t.after(() => {
        if (original) Object.defineProperty(globalThis, "GPUBufferUsage", original);
        else delete globalThis.GPUBufferUsage;
    });
    const scopes = [];
    return {
        buffers: [], failAllocation: false,
        pushErrorScope(type) { scopes.push({ type }); },
        async popErrorScope() { return scopes.pop().error ?? null; },
        createBuffer({ size }) {
            if (this.failAllocation) {
                this.failAllocation = false;
                scopes.find(({ type }) => type === "out-of-memory").error = { message: "simulated limit" };
            }
            const data = new ArrayBuffer(size);
            const buffer = { data, destroyed: false, getMappedRange: () => data, unmap() {},
                destroy() { this.destroyed = true; } };
            this.buffers.push(buffer);
            return buffer;
        },
    };
}

const use = (cache, tensor, size, start = 0) => cache.use(tensor, start, 1, size, (tile) =>
    ArrayBuffer.isView(tile) ? { marker: tile[0], gpu: false } : { marker: new Uint8Array(tile.data)[0], gpu: true });

test("prefill scratch reuses the exact buffer layout and retires mapped or over-budget buffers", () => {
    const device = { createBuffer: ({ size, usage }) => ({
        size, usage, mapState: "unmapped", destroyed: false, destroy() { this.destroyed = true; },
    }) };
    const pool = createGpuScratchPool(device, 16, 2);
    const a = pool.take(8, 1);
    pool.release(a);
    const b = pool.take(8, 2);
    assert.notEqual(a, b);
    assert.equal(pool.take(8, 1), a);
    pool.release(a);
    pool.release(b);
    const c = pool.take(12, 1);
    pool.release(c);
    assert.ok(a.destroyed && b.destroyed);
    const mapped = pool.take(4, 2);
    mapped.mapState = "mapped";
    pool.release(mapped);
    assert.ok(mapped.destroyed);
    pool.clear();
    assert.ok(c.destroyed);
});

test("automatic GPU and RAM budgets share the available system memory and respect manual limits", () => {
    const file = 34 * gib, free = 36 * gib;
    const auto = planWeightCache(file, free);
    assert.equal(auto.gpuLimit + auto.ramLimit + auto.reserve, free);
    assert.ok(auto.gpuLimit > 0 && auto.ramLimit > auto.gpuLimit && auto.reserve >= 2 * gib);
    assert.deepEqual(planWeightCache(file, null, { gpuGiB: 0, ramGiB: 8 }),
        { gpuLimit: 0, ramLimit: 8 * gib, reserve: 0 });
    assert.equal(planWeightCache(file, null).ramLimit, 0);
    assert.equal(planWeightCache(file, gib).gpuLimit, 0);
    assert.throws(() => planWeightCache(file, free, { ramGiB: -1 }), /Invalid weight cache budget/);
});

test("resident GPU tiles skip file reads and uploads, and evicted experts can return from RAM", async (t) => {
    const device = gpu(t), cache = createWeightCache(device, { gpuLimit: 20, ramLimit: 24 });
    const dense = source("blk.0.attn_q.weight", 16, 10);
    const experts = source("blk.1.ffn_up_exps.weight", 4, 20);
    assert.deepEqual(await use(cache, dense, 16), { marker: 10, gpu: true });
    assert.deepEqual(await use(cache, experts, 4), { marker: 20, gpu: true });
    assert.deepEqual(await use(cache, experts, 4, 1), { marker: 21, gpu: true });
    assert.ok(device.buffers[1].destroyed);
    assert.deepEqual(await use(cache, dense, 16), { marker: 10, gpu: true });
    assert.equal(device.buffers.length, 3);
    assert.deepEqual(await use(cache, experts, 4), { marker: 20, gpu: true });
    assert.equal(experts.reads, 2);
    assert.equal(dense.reads, 1);

    const miss = source("blk.2.attn_q.weight", 16, 30);
    assert.deepEqual(await use(cache, miss, 16), { marker: 30, gpu: false });
    assert.deepEqual(await use(cache, miss, 16), { marker: 30, gpu: false });
    assert.deepEqual([miss.reads, cache.stats().gpuBytes, cache.stats().ramBytes], [2, 20, 24]);
    assert.deepEqual([cache.stats().gpuHits, cache.stats().ramHits, cache.stats().fileBytes], [16, 4, 56]);
});

test("an allocation failure releases cached GPU weights without losing the RAM copy or hiding other errors", async (t) => {
    const device = gpu(t), cache = createWeightCache(device, { gpuLimit: 8, ramLimit: 8 });
    const a = source("output.weight", 4, 1), b = source("blk.1.attn_q.weight", 4, 2);
    await use(cache, a, 4);
    device.failAllocation = true;
    assert.deepEqual(await use(cache, b, 4), { marker: 2, gpu: false });
    assert.deepEqual(await use(cache, a, 4), { marker: 1, gpu: false });
    assert.ok(device.buffers.every((buffer) => buffer.destroyed));
    assert.equal(a.reads, 1);
    assert.ok(cache.stats().gpuReduced);
    await assert.rejects(cache.use(a, 0, 1, 4, () => { throw Error("broken shader"); }), /broken shader/);
});

test("a resident projection submits its complete row range without staging or counting a partial hit", async (t) => {
    const device = gpu(t), cache = createWeightCache(device, { gpuLimit: 12, ramLimit: 0 });
    const weight = source("output.weight", 4, 42);
    const submit = t.mock.fn((tiles) => assert.deepEqual(tiles, device.buffers));
    await use(cache, weight, 4, 0);
    assert.equal(await cache.useResident(weight, 3, 1, 4, submit), false);
    assert.equal(cache.stats().gpuHits, 0);
    await use(cache, weight, 4, 1);
    await use(cache, weight, 4, 2);
    assert.equal(await cache.useResident(weight, 3, 1, 4, submit), true);
    assert.equal(submit.mock.callCount(), 1);
    assert.equal(weight.reads, 3);
    assert.equal(cache.stats().gpuHits, 12);
});

test("resident batch admits every projection together and checks residency without counting a read", async (t) => {
    const device = gpu(t), cache = createWeightCache(device, { gpuLimit: 12, ramLimit: 0 });
    const first = source("blk.0.attn_q.weight", 4, 1), second = source("output.weight", 4, 2);
    const plans = [first, second].map((tensor) => ({ tensor, rows: 1, tile: 1, stride: 4 }));
    const submit = t.mock.fn((tiles) => assert.deepEqual(tiles, [[device.buffers[0]], [device.buffers[1]]]));
    await use(cache, first, 4);
    assert.equal(await cache.useResidentBatch(plans, submit), false);
    assert.equal(submit.mock.callCount(), 0);
    await use(cache, second, 4);
    assert.equal(await cache.useResidentBatch(plans), true);
    assert.equal(cache.stats().gpuHits, 0);
    assert.equal(await cache.useResidentBatch(plans, submit), true);
    assert.equal(cache.stats().gpuHits, 8);
    assert.equal(submit.mock.callCount(), 1);
    assert.equal(await cache.useResidentBatch(plans, submit, 2), true);
    assert.equal(cache.stats().gpuHits, 24);
    assert.equal(submit.mock.callCount(), 2);
    assert.equal(first.reads + second.reads, 2);
});

test("cold dense staging makes one bounded read and preserves individual tail and RAM cache tiles", async (t) => {
    const device = gpu(t), cache = createWeightCache(device, { gpuLimit: 20, ramLimit: 20 });
    const reads = [], tensor = {
        name: "output.weight",
        readRows(start, count) {
            reads.push([start, count]);
            return Uint8Array.from({ length: count * 4 }, (_, i) => 80 + start + (i >> 2));
        },
    };
    const plan = { tensor, rows: 5, tile: 2, stride: 4 };
    let tiles;
    assert.equal(await cache.useColdDense(plan, 0, 3, (buffers) => { tiles = buffers; }), true);
    assert.deepEqual(reads, [[0, 5]]);
    assert.deepEqual(tiles.map(({ data }) => [...new Uint8Array(data)]),
        [[80, 80, 80, 80, 81, 81, 81, 81], [82, 82, 82, 82, 83, 83, 83, 83], [84, 84, 84, 84]]);
    assert.equal(cache.stats().fileBytes, 20);
    assert.equal(cache.stats().gpuBytes, 20);
    assert.equal(cache.stats().ramBytes, 20);
    assert.equal(await cache.useResidentBatch([plan]), true);
    cache.releaseGpu();
    assert.deepEqual(await use(cache, tensor, 4, 4), { marker: 84, gpu: false });
    assert.deepEqual(reads, [[0, 5]]);
});

test("failed batched upload leaves no GPU tiles and can replay the same weights from RAM", async (t) => {
    const device = gpu(t), cache = createWeightCache(device, { gpuLimit: 8, ramLimit: 8 });
    const tensor = source("output.weight", 8, 7);
    const submit = t.mock.fn();
    device.failAllocation = true;
    assert.equal(await cache.useColdDense({ tensor, rows: 2, tile: 1, stride: 4 }, 0, 2, submit), false);
    assert.equal(submit.mock.callCount(), 0);
    assert.ok(cache.stats().gpuReduced);
    assert.equal(cache.stats().gpuBytes, 0);
    assert.ok(device.buffers.every(({ destroyed }) => destroyed));
    assert.deepEqual(await use(cache, tensor, 4), { marker: 7, gpu: false });
    assert.equal(tensor.reads, 1);
});

test("cold read-ahead starts I/O without allocating GPU memory and consumes the exact range once", async (t) => {
    const device = gpu(t), cache = createWeightCache(device, { gpuLimit: 12, ramLimit: 0 });
    let resolveRead, reads = 0;
    const tensor = {
        name: "blk.0.attn_q.weight",
        readRows(start, count) {
            assert.deepEqual([start, count], [2, 1]);
            reads++;
            return new Promise((resolve) => { resolveRead = resolve; });
        },
    };
    const plan = { tensor, rows: 3, tile: 1, stride: 4 };
    const ticket = cache.prefetchColdDense(plan, 2, 3);
    assert.equal(reads, 1);
    assert.equal(device.buffers.length, 0);
    resolveRead(new Uint8Array([7, 9, 8, 5]));
    const submit = t.mock.fn(([buffer]) => assert.deepEqual([...new Uint8Array(buffer.data)], [7, 9, 8, 5]));
    assert.equal(await cache.useColdDense(plan, 2, 3, submit, ticket), true);
    assert.equal(submit.mock.callCount(), 1);
    assert.equal(cache.prefetchColdDense(plan, 2, 3), null);
    assert.equal(cache.stats().fileBytes, 4);
    assert.equal(reads, 1);
});

test("a consumed read-ahead error is surfaced before any upload or dispatch", async (t) => {
    const device = gpu(t), cache = createWeightCache(device, { gpuLimit: 8, ramLimit: 0 });
    const plan = { tensor: source("output.weight", 2, 1), rows: 2, tile: 1, stride: 4 };
    const ticket = cache.prefetchColdDense(plan, 0, 2);
    const submit = t.mock.fn();
    await assert.rejects(cache.useColdDense(plan, 0, 2, submit, ticket), /Truncated projection tile/);
    assert.equal(submit.mock.callCount(), 0);
    assert.equal(device.buffers.length, 0);
});

test("a projection that needs the cache's GPU memory is retried once from RAM", async (t) => {
    const cache = createWeightCache(gpu(t), { gpuLimit: 8, ramLimit: 8 });
    const tensor = source("output.weight", 4, 42);
    await use(cache, tensor, 4);
    const inputs = [];
    const result = await cache.use(tensor, 0, 1, 4, (tile) => {
        inputs.push(ArrayBuffer.isView(tile));
        if (!ArrayBuffer.isView(tile)) throw new WebGpuMemoryError("not enough scratch");
        return tile[0];
    });
    assert.equal(result, 42);
    assert.deepEqual(inputs, [false, true]);
    assert.equal(tensor.reads, 1);
    assert.equal(cache.stats().gpuBytes, 0);
});

test("low system RAM shrinks the cache before admitting another weight tile", async (t) => {
    let now = 0;
    t.mock.method(performance, "now", () => now);
    const cache = createWeightCache(null, { gpuLimit: 0, ramLimit: 12, reserve: 10 }, { measureRam: async () => 6 });
    const dense = source("output.weight", 4, 1), expert = source("mtp.ffn_down_exps.weight", 4, 2);
    await use(cache, dense, 4);
    await use(cache, expert, 4);
    now = 3000;
    await use(cache, dense, 4);
    assert.ok(cache.stats().ramReduced);
    assert.deepEqual([cache.stats().ramBytes, cache.stats().ramLimit, dense.reads], [4, 4, 1]);
    await use(cache, expert, 4);
    assert.equal(expert.reads, 2);
});
