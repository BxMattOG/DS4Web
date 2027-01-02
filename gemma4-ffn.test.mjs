import assert from "node:assert/strict";
import { test } from "node:test";
import { createFlashKernels, flashRowBytes, prepareGemmaHead, F16, Q4_0, Q8_0 } from "./flash-kernels.js";
import { createGemmaAttention, createGemmaHistory } from "./gemma4-attention.js";
import { checkPairedScaleBudget, fixedQ4Plan, pairedScalePlan, prepareFixedQ4, preparePairedScales } from "./gemma4-paired.js";
import { gemmaLayouts, gemmaShape } from "./gemma4-weights.js";
import { createWeightCache, planWeightCache } from "./weight-cache.js";
import { computeShader } from "./gpu-dispatch.js";

globalThis.GPUBufferUsage ??= { STORAGE: 128, UNIFORM: 64, COPY_DST: 8, COPY_SRC: 4, MAP_READ: 1 };
globalThis.GPUMapMode ??= { READ: 1 };

// Record actual dispatches, resources and aligned span offsets. Numerical
// validation of WGSL lives in the browser's Gemma self-test.
async function fixture(t, { tiled = false, gemmaTileLimit, limits, gemmaBenchmark } = {}) {
    const calls = [], buffers = [], modules = [], builds = [], copies = [];
    t.mock.method(globalThis, "fetch", async (url) => {
        modules.push(url.pathname.split("/").at(-1));
        return { ok: true, text: async () => "" };
    });
    const device = {
        features: new Set(tiled ? ["subgroups"] : []),
        limits: { maxComputeWorkgroupsPerDimension: 65535, maxStorageBufferBindingSize: 128 * 1024 ** 2,
            maxBufferSize: 256 * 1024 ** 2, minUniformBufferOffsetAlignment: 256,
            maxComputeWorkgroupStorageSize: 16384, maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupSizeX: 256, ...limits },
        createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
        async createComputePipelineAsync({ compute }) {
            builds.push(compute.entryPoint);
            return { name: compute.entryPoint, constants: compute.constants, getBindGroupLayout: () => ({}) };
        },
        pushErrorScope() {}, async popErrorScope() { return null; },
        createBuffer(options) {
            const data = new ArrayBuffer(options.size);
            const buffer = { ...options, data, destroyed: 0, destroy() { this.destroyed++; },
                getMappedRange: () => data, unmap() {}, async mapAsync() {} };
            buffers.push(buffer);
            return buffer;
        },
        queue: {
            writeBuffer(buffer, offset, data) {
                new Uint8Array(buffer.data).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), offset);
            },
            submit() {},
        },
        createBindGroup: ({ entries }) => entries.map(({ resource }) => resource),
        createCommandEncoder() {
            return {
                copyBufferToBuffer(from, offset, to) { copies.push({ from, to }); }, finish() {},
                beginComputePass() {
                    let name, constants, resources;
                    return {
                        setPipeline(pipeline) { name = pipeline.name; constants = pipeline.constants; },
                        setBindGroup(index, entries) { resources = entries; },
                        dispatchWorkgroups(x, y = 1) {
                            const last = resources.at(-1);
                            const span = last.size === 16 ? [...new Uint32Array(last.buffer.data, last.offset, 4)] : null;
                            calls.push({ name, constants, x, y, span, resources, input: resources[1].buffer, output: resources[2]?.buffer });
                        },
                        end() {},
                    };
                },
            };
        },
    };
    const kernels = await createFlashKernels(device, undefined, null, { gemmaTileLimit, gemmaBenchmark });
    return { device, kernels, calls, buffers, modules, builds, copies };
}

function tensor(type, columns = 96, rows = 160) {
    return { type, columns, rows, readRows: async (_, count) => new Uint8Array(count * flashRowBytes(type, columns)) };
}

const input = (batch) => Array.from({ length: batch }, () => new Float32Array(96));

test("kernel construction is idle and a packed Gemma turn skips general pipelines", async (t) => {
    const { device, kernels, modules, builds } = await fixture(t);
    await createGemmaAttention(device);
    assert.deepEqual(modules, []);
    assert.deepEqual(builds, []);
    const model = { tied: true, head: { tensor(name) {
        assert.equal(name, "token_embd");
        return tensor(Q8_0);
    } } };
    const pending = prepareGemmaHead(device, model);
    assert.equal(pending, prepareGemmaHead(device, model));
    await Promise.all([pending, kernels.gemmaMatvec(tensor(Q8_0), input(1))]);
    const next = await createFlashKernels(device);
    await next.gemmaMatvec(tensor(Q4_0), input(1));
    assert.deepEqual(modules, ["gemma4-packed.wgsl"]);
    assert.deepEqual(builds, ["gemma_packed_decode"]);
});

test("floating Gemma and general vector paths request only the entries they use", async (t) => {
    const { device, kernels, modules, builds } = await fixture(t);
    const head = tensor(F16);
    await prepareGemmaHead(device, { tied: false, head: { tensor(name) {
        assert.equal(name, "output");
        return head;
    } } });
    await kernels.gemmaMatvec(head, input(1));
    assert.deepEqual(builds, ["expert_project"]);
    const [row] = input(1);
    for (const runtime of [kernels, await createFlashKernels(device)]) {
        await runtime.matvec(head, row);
        await runtime.attention(row, row, null, row.length);
        await runtime.indexScores(row, row, Float32Array.of(1), row.length);
    }
    assert.deepEqual(modules, ["flash-kernels.wgsl"]);
    assert.deepEqual(builds, ["expert_project", "project", "attend", "index_scores"]);
});

test("a failed lazy build is retryable and cancellation during compilation prevents submission", async (t) => {
    const { device, kernels, modules, calls } = await fixture(t);
    const controller = new AbortController();
    const cancelled = await createFlashKernels(device, controller.signal);
    const compile = device.createComputePipelineAsync;
    let attempts = 0;
    device.createComputePipelineAsync = (options) => {
        if (++attempts === 1) return Promise.reject(new Error("pipeline failed"));
        controller.abort();
        return compile(options);
    };
    const [row] = input(1);
    const run = (runtime) => runtime.attention(row, row, null, row.length);
    await assert.rejects(run(kernels), /pipeline failed/);
    await assert.rejects(run(cancelled), { name: "AbortError" });
    assert.equal(calls.length, 0);
    await run(kernels);
    assert.equal(calls.length, 1);
    assert.equal(attempts, 2);
    assert.equal(modules.length, 1);
});

test("shared pipelines keep profiling callbacks local to each dispatch", async (t) => {
    const { device, builds } = await fixture(t);
    const shader = computeShader(device, "gemma4-attention");
    const seen = [];
    const load = (owner) => shader.lazyVector("gemma_attend", { kv_half: 0 }, (encoder) => {
        seen.push(owner);
        return encoder.beginComputePass();
    });
    const first = load(1), second = load(2);
    const [a, b, same] = await Promise.all([first(), second(), first()]);
    assert.equal(a, same);
    const [row] = input(1);
    for (const run of [a, b, same]) await run(row, row, new Uint32Array(4), 1, 4);
    assert.deepEqual(seen, [1, 2, 1]);
    assert.deepEqual(builds, ["gemma_attend"]);
});

test("portable and tiled prefill allow 96 rows only within WebGPU limits", async (t) => {
    for (const tiled of [false, true]) {
        const { kernels } = await fixture(t, { tiled });
        assert.equal(kernels.gemmaPrefillRows, 96);
        assert.deepEqual(kernels.gemmaWideRows(15360), [128, 160, 192]);
        for (const [groups, caps] of [[15359, []], [15360, [128]], [23039, [128, 160]]]) {
            const limits = { maxComputeWorkgroupsPerDimension: groups };
            assert.deepEqual((await fixture(t, { tiled, limits })).kernels.gemmaWideRows(15360), caps);
        }
        for (const limits of [{ maxBufferSize: 8 * 1024 ** 2 }, { maxStorageBufferBindingSize: 8 * 1024 ** 2 },
            { maxComputeWorkgroupsPerDimension: 8192 }, { maxComputeInvocationsPerWorkgroup: 64 },
            { maxComputeWorkgroupSizeX: 64 }]) {
            const { kernels } = await fixture(t, { tiled, limits });
            assert.equal(kernels.gemmaPrefillRows, undefined);
            assert.deepEqual(kernels.gemmaWideRows(15360), []);
        }
    }
});

test("four-query attention is lazy, respects limits and shares its pipeline across page shapes", async (t) => {
    for (const limits of [{ maxComputeInvocationsPerWorkgroup: 64 }, { maxComputeWorkgroupSizeX: 64 },
        { maxComputeWorkgroupStorageSize: 8192 }]) {
        const { kernels, modules } = await fixture(t, { limits });
        assert.equal(await kernels.gemmaQueryTile(false), null);
        assert.deepEqual(modules, []);
    }
    const { device, kernels, builds, calls, modules } = await fixture(t);
    const attention = await createGemmaAttention(device);
    assert.deepEqual(modules, []);
    const create = device.createBuffer;
    device.createBuffer = (options) => {
        const buffer = create(options);
        if (options.usage & GPUBufferUsage.MAP_READ) new Float32Array(buffer.data).fill(1);
        return buffer;
    };
    const history = createGemmaHistory(16, 1, 0);
    history.restore(0, new Float32Array(170 * history.stride), 170);
    const tile = await kernels.gemmaQueryTile(false);
    assert.equal((await kernels.gemmaQueryTile(false)).pipeline, tile.pipeline);
    assert.deepEqual(modules, ["gemma4-query-tile.wgsl"]);
    for (const [n, end, pageRows] of [[8, 8, 128], [11, 170, 128], [16, 170, 0], [17, 170, 0]]) {
        const queries = Array(n).fill(new Float32Array(32));
        const result = await attention(queries, history, queries.map((_, i) => [0, end - n + i + 1]), false, tile);
        assert.equal(result.length, n);
        const { name, x, y, resources } = calls.pop();
        assert.equal(name, "gemma_attend_four");
        assert.deepEqual([x, y], [2, Math.ceil(n / 4)]);
        assert.deepEqual([...new Uint32Array(resources[3].buffer.data)], [16, 2, 1, 0, pageRows, 0]);
    }
    assert.deepEqual(builds, ["gemma_attend_four"]);
    await attention([new Float32Array(32)], history, [[0, 1]], false, tile);
    assert.equal(calls.pop().name, "gemma_attend");
    await attention(input(8), history, Array(8).fill([0, 8]));
    assert.equal(calls.pop().name, "gemma_attend");
});

test("192 global queries can share an eight-page readback within device binding limits", async (t) => {
    const { device, calls, buffers } = await fixture(t, { limits: { maxStorageBufferBindingSize: 16 * 1024 ** 2 } });
    const create = device.createBuffer;
    device.createBuffer = (options) => {
        const buffer = create(options);
        // Supply a nonzero softmax denominator for each simulated query.
        if (options.usage & GPUBufferUsage.MAP_READ) new Float32Array(buffer.data).fill(1);
        return buffer;
    };
    const history = createGemmaHistory(512, 1, 0);
    history.restore(0, new Float32Array(1024 * history.stride), 1024);
    const queries = Array(192).fill(new Float32Array(16 * 512));
    const attention = await createGemmaAttention(device);
    await attention(queries, history, queries.map((_, i) => [0, 833 + i]), true);
    assert.equal(calls.length, 1);
    assert.equal(calls[0].resources[0].buffer.size, 4 * 1024 ** 2);
    assert.ok(buffers.every((b) => b.size <= device.limits.maxStorageBufferBindingSize && b.destroyed === 1));
});

test("portable projections select scalar, eight-token and tail kernels without over-dispatching", async (t) => {
    const { kernels, calls, buffers } = await fixture(t);
    for (const type of [Q4_0, Q8_0]) {
        for (const batch of [1, 2, 4, 7, 8, 9, 15, 16, 31, 32, 33, 34, 35, 36, 37, 38, 39, 73, 95, 96, 128, 156, 160, 191, 192]) {
            await kernels.gemmaMatvec(tensor(type), input(batch));
            const call = calls.pop();
            const eight = batch > 32 || batch % 8 === 0;
            assert.equal(call.name, batch === 1 ? "gemma_packed_decode" : eight ? "gemma_packed_eight" : "gemma_packed");
            assert.equal(call.y, Math.ceil(batch / (eight ? 8 : 4)));
            assert.equal(call.span[0], 0);
        }
    }
    assert.ok(buffers.every((buffer) => buffer.destroyed === 1));
});

test("only the up projection consumes the gate, including mixed formats and short final tiles", async (t) => {
    const tileLimit = 102 * 7;
    const { kernels, calls, buffers } = await fixture(t, { gemmaTileLimit: tileLimit });
    for (const [gate, up] of [[Q4_0, Q4_0], [Q8_0, Q8_0], [Q4_0, Q8_0], [F16, Q4_0]]) {
        const plans = [tensor(gate), tensor(up), tensor(Q4_0, 160, 96)];
        for (const batch of [1, 8, 9]) {
            await kernels.gemmaFfn(...plans, input(batch));
            const gateBuffer = calls[0].output;
            for (const [index, plan] of plans.entries()) {
                const tile = Math.floor(tileLimit / flashRowBytes(plan.type, plan.columns));
                for (let first = 0; first < plan.rows; first += tile) {
                    const call = calls.shift();
                    assert.equal(call.x, Math.min(tile, plan.rows - first));
                    assert.deepEqual(call.span.slice(0, 3), [+(index === 1), first, plan.rows]);
                    assert.equal(index === 2 ? call.input : call.output, gateBuffer);
                }
            }
            assert.equal(calls.length, 0);
        }
    }
    assert.ok(buffers.every((buffer) => buffer.destroyed === 1));
});

test("an unpacked up projection keeps the intermediate buffer and separate GeGLU", async (t) => {
    const { kernels, calls } = await fixture(t);
    await kernels.gemmaFfn(tensor(Q4_0), tensor(F16), tensor(Q8_0, 160, 96), input(8));
    assert.deepEqual(calls.map((call) => call.name),
        ["gemma_packed_eight", "expert_project", "gemma_geglu", "gemma_packed_eight"]);
    assert.notEqual(calls[0].output, calls[1].output);
    assert.equal(calls[0].output, calls[3].input);
    assert.equal(calls[1].span[0], 0);
});

test("shared-memory tiled prefill keeps its own projection and activation path", async (t) => {
    const { kernels, calls, modules } = await fixture(t, { tiled: true });
    await kernels.gemmaFfn(tensor(Q4_0), tensor(Q8_0), tensor(Q4_0, 160, 96), input(32));
    assert.deepEqual(modules, ["gemma4-packed.wgsl"]);
    assert.deepEqual(calls.map((call) => call.name),
        ["gemma_packed_prefill", "gemma_packed_prefill", "gemma_geglu", "gemma_packed_prefill"]);
    assert.equal(calls[1].y, 2);
    assert.equal(calls[1].span[0], 0);
    assert.notEqual(calls[0].output, calls[1].output);
});

test("compact prefill changes only eligible tiled dispatches and reuses both pipeline builds", async (t) => {
    const seen = [];
    const gemmaBenchmark = { variant: {}, projection: (kind) => seen.push(kind) };
    const { kernels, calls, builds } = await fixture(t, { tiled: true, gemmaBenchmark });
    for (const batch of [8, 9, 15, 16, 17, 20, 24, 25, 32, 47, 48, 49, 52, 56, 63, 64, 65, 96]) {
        for (const compactTail of [true, false]) {
            gemmaBenchmark.variant = { compactTail };
            await kernels.gemmaMatvec(tensor(Q4_0), input(batch));
            const active = compactTail && [8, 17, 20, 24, 49, 52, 56, 65].includes(batch);
            assert.equal(calls.length, 1);
            const { name, x, y, constants } = calls.pop();
            assert.deepEqual([name, x, y], ["gemma_packed_prefill", 10, Math.ceil(batch / 16)]);
            assert.deepEqual(constants, active ? { compact_prefill_tail: true } : undefined);
            assert.equal(seen.pop(), active ? "tiledTail" : "tiled");
        }
    }
    assert.deepEqual(builds, ["gemma_packed_prefill", "gemma_packed_prefill"]);
    gemmaBenchmark.variant = { compactTail: true };
    await kernels.gemmaFfn(tensor(Q4_0), tensor(Q8_0), tensor(Q4_0, 160, 96), input(52));
    assert.deepEqual(calls.map((c) => c.constants?.compact_prefill_tail), [true, true, undefined, true]);
    assert.equal(calls[2].name, "gemma_geglu");
    for (const batch of [1, 7]) await kernels.gemmaMatvec(tensor(Q4_0), input(batch));
    const portable = await fixture(t, { gemmaBenchmark });
    await portable.kernels.gemmaMatvec(tensor(Q4_0), input(52));
    assert.deepEqual(seen, ["tiledTail", "tiledTail", "tiledTail", "single", "packed4", "packed8"]);
});

test("benchmark portable rows override a tiled adapter and reset between turns", async (t) => {
    const seen = [];
    const gemmaBenchmark = { variant: {}, projection: (kind) => seen.push(kind) };
    const { kernels, calls } = await fixture(t, { tiled: true, gemmaBenchmark });
    for (const [packedRows, batch, name] of [[4, 16, "gemma_packed"], [8, 15, "gemma_packed_eight"],
        [8, 7, "gemma_packed"], [8, 1, "gemma_packed_decode"], [undefined, 16, "gemma_packed_prefill"]]) {
        gemmaBenchmark.variant = { packedRows };
        await kernels.gemmaMatvec(tensor(Q4_0), input(batch));
        assert.equal(calls.pop().name, name);
    }
    assert.deepEqual(seen, ["packed4", "packed8", "packed4", "single", "tiled"]);
});

async function streamingFixture(t, gemmaBenchmark) {
    const { device, calls, buffers, copies } = await fixture(t, { limits: { minStorageBufferOffsetAlignment: 256 } });
    device.queue.onSubmittedWorkDone = async () => {};
    const controller = new AbortController();
    const { signal } = controller;
    const cache = createWeightCache(device, { gpuLimit: 0, ramLimit: 65536 }, { signal, streamWindowBytes: 1024 });
    const kernels = await createFlashKernels(device, signal, cache, { gemmaTileLimit: 1024, gemmaBenchmark });
    kernels.beginGemmaProjections();
    return { device, calls, buffers, controller, cache, kernels, copies };
}

test("benchmark queue settings change fences without changing projection uploads or later defaults", async (t) => {
    const benchmark = { variant: {}, projection() {} };
    const { cache, kernels } = await streamingFixture(t, benchmark);
    const matrix = tensor(Q4_0);
    for (const [streamDepth, fences] of [[undefined, 8], [4, 4], [6, 2], [undefined, 8]]) {
        benchmark.variant = { streamDepth };
        const before = cache.stats();
        await kernels.gemmaMatvec(matrix, input(1));
        const after = cache.stats();
        // Nine windows per projection, with output mapping covering the last one.
        assert.equal(after.streamWindows - before.streamWindows, 9);
        assert.equal(after.streamBytes - before.streamBytes, matrix.rows * flashRowBytes(Q4_0, matrix.columns));
        assert.equal(after.streamFences - before.streamFences, fences);
        if (before.streamWindows) assert.equal(after.fileBytes, before.fileBytes);
    }
    kernels.endGemmaProjections();
});

test("streamed projections refresh activations, reuse groups and release scratch at phase end", async (t) => {
    const { device, calls, buffers, cache, kernels } = await streamingFixture(t);
    const bind = t.mock.method(device, "createBindGroup");
    const matrix = tensor(Q4_0);
    await kernels.gemmaMatvec(matrix, input(1));
    const allocations = buffers.length, groups = bind.mock.callCount();
    assert.ok(groups > 2);
    const rows = input(1);
    rows[0][0] = 17;
    kernels.beginGemmaProjections();
    await kernels.gemmaMatvec(matrix, rows);
    assert.equal(buffers.length, allocations);
    assert.equal(bind.mock.callCount(), groups);
    assert.equal(calls[0].input, calls.at(-1).input);
    assert.equal(new Float32Array(calls[0].input.data)[0], 17);
    assert.equal(cache.stats().streamBytes, 2 * matrix.rows * flashRowBytes(Q4_0, matrix.columns));
    kernels.endGemmaProjections();
    assert.ok(buffers.every((b) => b.destroyed === 1));
});

test("projection OOM retries without scratch before sacrificing the weight stream", async (t) => {
    const { device, buffers, cache, kernels } = await streamingFixture(t);
    let popped = 0;
    device.popErrorScope = async () => ++popped === 2 ? { message: "injected OOM" } : null;
    const matrix = tensor(Q4_0);
    await kernels.gemmaMatvec(matrix, input(1));
    assert.equal(cache.stats().streamBytes, 2 * matrix.rows * flashRowBytes(Q4_0, matrix.columns));
    assert.equal(cache.stats().streamReduced, false);
    assert.ok(buffers.every((b) => b.destroyed === 1));
    await kernels.gemmaMatvec(matrix, input(1));
    assert.ok(buffers.every((b) => b.destroyed === 1));
    kernels.endGemmaProjections();
});

test("cancellation during streaming releases the whole projection pool without retrying", async (t) => {
    const { device, buffers, controller, kernels } = await streamingFixture(t);
    await kernels.gemmaMatvec(tensor(Q8_0), input(1));
    const submit = t.mock.method(device.queue, "submit", () => controller.abort());
    await assert.rejects(kernels.gemmaMatvec(tensor(Q4_0), input(2)), { name: "AbortError" });
    assert.equal(submit.mock.callCount(), 1);
    assert.ok(buffers.every((b) => b.destroyed === 1));
    kernels.endGemmaProjections();
});

test("a reduced stream budget retires existing scratch before the next projection", async (t) => {
    const { buffers, cache, kernels } = await streamingFixture(t);
    const matrix = tensor(Q4_0);
    await kernels.gemmaMatvec(matrix, input(1));
    cache.stream.disable();
    await kernels.gemmaMatvec(matrix, input(1));
    assert.ok(buffers.every((b) => b.destroyed === 1));
    kernels.endGemmaProjections();
});

test("an unpacked head can reclaim earlier packed scratch before giving up streaming", async (t) => {
    const { device, buffers, cache, kernels } = await streamingFixture(t);
    await kernels.gemmaMatvec(tensor(Q4_0), input(1));
    let popped = 0;
    device.popErrorScope = async () => ++popped === 2 ? { message: "injected OOM" } : null;
    await kernels.gemmaMatvec(tensor(F16), input(1));
    assert.equal(cache.stats().streamReduced, false);
    assert.ok(buffers.every((b) => b.destroyed === 1));
    kernels.endGemmaProjections();
});

test("projection validation failures destroy cached resources and propagate", async (t) => {
    const { device, buffers, kernels } = await streamingFixture(t);
    const submit = t.mock.method(device.queue, "submit");
    let popped = 0;
    device.popErrorScope = async () => ++popped === 1 ? { message: "invalid binding" } : null;
    await assert.rejects(kernels.gemmaMatvec(tensor(Q4_0), input(1)), /invalid binding/);
    assert.equal(popped, 2);
    assert.ok(submit.mock.callCount() > 0);
    assert.ok(buffers.every((b) => b.destroyed === 1));
    kernels.endGemmaProjections();
});

function pagedLayer(batch = 1) {
    const matrices = [tensor(Q8_0, 64, 96), tensor(Q4_0), tensor(Q8_0), tensor(Q4_0, 160, 96)];
    const mixed = Array.from({ length: batch }, () => new Float32Array(64));
    const vector = (n) => new Float32Array(96).fill(n);
    const options = { rows: input(batch), postAttn: vector(1), ffnScale: vector(2), postFfn: vector(3), factor: 0.75, epsilon: 1e-6 };
    return [matrices, mixed, options];
}

test("paged fusion dispatches residuals only on final tiles and reads back the scaled result once", async (t) => {
    const { kernels, calls, copies, device, buffers } = await streamingFixture(t);
    const [matrices, mixed, options] = pagedLayer();
    const bind = t.mock.method(device, "createBindGroup");
    await kernels.gemmaPagedFfn(matrices, mixed, options);
    const steps = calls.filter((c) => c.name !== "gemma_packed_decode");
    assert.deepEqual(steps.map((c) => c.name), ["gemma_prefill_residual", "gemma_prefill_norm", "gemma_prefill_residual"]);
    const [post, norm, final] = steps;
    assert.equal(post.resources[0].buffer, calls[0].output);
    assert.equal(norm.resources[0].buffer, post.output);
    assert.equal(calls[calls.indexOf(norm) + 1].input, norm.output);
    assert.equal(final.output, post.output);
    assert.equal(copies.length, 1);
    assert.equal(copies[0].from, final.output);
    const allocations = buffers.length, groups = bind.mock.callCount();
    options.rows[0][0] = 9;
    options.postAttn.fill(4);
    options.ffnScale.fill(5);
    options.postFfn.fill(6);
    options.factor = 0.25;
    await kernels.gemmaPagedFfn(matrices, mixed, options);
    assert.equal(bind.mock.callCount(), groups);
    assert.equal(buffers.length, allocations);
    assert.equal(new Float32Array(final.output.data)[0], 9);
    assert.deepEqual(steps.map((c) => new Float32Array(c.input.data)[0]), [4, 5, 6]);
    assert.equal(new Float32Array(final.resources[3].buffer.data)[1], 0.25);
    assert.equal(copies.length, 2);
    kernels.endGemmaProjections();
    assert.ok(buffers.every((b) => b.destroyed === 1));
});

test("tiled paged fusion preserves separate GeGLU and handles different attention and residual widths", async (t) => {
    const { kernels, calls, copies, buffers } = await fixture(t, { tiled: true });
    const output = await kernels.gemmaPagedFfn(...pagedLayer(9));
    assert.equal(output.length, 9);
    assert.equal(output[0].length, 96);
    assert.deepEqual(calls.map((c) => c.name), ["gemma_packed_prefill", "gemma_prefill_residual", "gemma_prefill_norm",
        "gemma_packed_prefill", "gemma_packed_prefill", "gemma_geglu", "gemma_packed_prefill", "gemma_prefill_residual"]);
    assert.equal(calls.at(-1).x, 9);
    assert.equal(copies.length, 1);
    assert.ok(buffers.every((b) => b.destroyed === 1));
});

test("unsupported paged layers bypass fusion before allocating or dispatching", async (t) => {
    const { kernels, calls, buffers, modules } = await fixture(t);
    const [matrices, mixed, options] = pagedLayer();
    matrices[2].type = F16;
    assert.equal(await kernels.gemmaPagedFfn(matrices, mixed, options), null);
    matrices[2].type = Q4_0;
    options.ffnScale = new Float32Array(32);
    assert.equal(await kernels.gemmaPagedFfn(matrices, mixed, options), null);
    assert.equal(calls.length + buffers.length + modules.length, 0);
});

test("paged fusion OOM retires scratch and returns control before reducing streaming or evicting weights", async (t) => {
    const { device, kernels, cache, buffers, calls } = await streamingFixture(t);
    let popped = 0;
    device.popErrorScope = async () => ++popped === 2 ? { message: "injected OOM" } : null;
    const args = pagedLayer();
    assert.equal(await kernels.gemmaPagedFfn(...args), null);
    assert.equal(cache.stats().streamReduced, false);
    assert.ok(buffers.every((b) => b.destroyed === 1));
    const count = calls.length;
    assert.equal(await kernels.gemmaPagedFfn(...args), null);
    assert.equal(calls.length, count);
    await kernels.gemmaMatvec(args[0][0], args[1]);
    assert.ok(calls.length > count);
    kernels.endGemmaProjections();
});

test("paged fusion does not retry cancellation as an unfused layer", async (t) => {
    const { device, controller, kernels, buffers } = await streamingFixture(t);
    const submit = t.mock.method(device.queue, "submit", () => controller.abort());
    await assert.rejects(kernels.gemmaPagedFfn(...pagedLayer()), { name: "AbortError" });
    assert.equal(submit.mock.callCount(), 1);
    assert.ok(buffers.every((b) => b.destroyed === 1));
    kernels.endGemmaProjections();
});

test("12B paired scales fit the selected 10 GiB budget and reject 8 GiB or automatic caching", () => {
    const { head, layers } = gemmaLayouts(gemmaShape);
    const bind = (layout) => ({ tensor(id) {
        const { dims: [columns, rows] } = layout.find((spec) => spec.id === id);
        return tensor(id === "token_embd" ? Q8_0 : Q4_0, columns, rows);
    } });
    const limits = { maxComputeWorkgroupSizeX: 256, maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupStorageSize: 16384 };
    const model = { shape: gemmaShape, head: bind(head), layers: layers.map(bind), tied: true };
    const plan = pairedScalePlan(model, limits);
    assert.equal(plan.bytes, 1592524800);
    const fileBytes = 7219673216;
    const tileRows = (stride) => Math.floor(16 * 1024 ** 2 / stride);
    const reserve = (gpuGiB) => checkPairedScaleBudget(plan, planWeightCache(fileBytes + plan.bytes, null, { gpuGiB }), tileRows);
    // The fixed shader also works with a partial cache. Only the first layer has to fit.
    const fixed = (gpuLimit) => fixedQ4Plan(model, limits, { gpuLimit }, tileRows);
    assert.deepEqual(fixed(2 * 1024 ** 3), { blocks: 480, columns: 15360, rows: 3840, firstLayerBytes: 126074880 });
    assert.equal(fixed(126074880).blocks, 480);
    assert.throws(() => fixed(126074879), /first layer/);
    assert.equal(reserve(10), 8793292800);
    for (const limit of [null, 0, 2, 8]) assert.throws(() => reserve(limit), /8.19 GiB/);
});

test("paired down layout reserves both weight copies and rejects unsupported projections", () => {
    const limits = { maxComputeWorkgroupSizeX: 128, maxComputeInvocationsPerWorkgroup: 128, maxComputeWorkgroupStorageSize: 512 };
    const down = tensor(Q4_0, 15360, 3840), other = tensor(Q4_0, 3840, 15360), head = tensor(Q8_0, 3840, 262144);
    const model = { shape: { hidden: 15360, embedding: 3840, sliding: [false] }, tied: true, head: { tensor: () => head },
        layers: [{ tensor: (id) => id === "ffn_down" ? down : other }] };
    const plan = pairedScalePlan(model, limits);
    assert.equal(plan.stride, 8640);
    assert.equal(plan.blocks, 480);
    assert.equal(plan.bytes, 33177600);
    const minimum = 7 * 33177600 + 262144 * 4080;
    assert.equal(checkPairedScaleBudget(plan, { gpuLimit: minimum }, () => 100), minimum);
    assert.throws(() => checkPairedScaleBudget(plan, { gpuLimit: minimum - 1 }, () => 100), /GPU weight cache/);
    assert.throws(() => pairedScalePlan(model, { ...limits, maxComputeWorkgroupSizeX: 64 }), /128-thread/);
    head.type = F16;
    assert.throws(() => pairedScalePlan(model, limits), /output head/);
    head.type = Q8_0;
    down.type = Q8_0;
    assert.throws(() => pairedScalePlan(model, limits), /Q4_0 FFN down/);
    down.type = Q4_0;
    down.columns = model.shape.hidden = 15328;
    assert.throws(() => pairedScalePlan(model, limits), /512 columns/);
});

test("the weight budget counts alignment for each tile and the final short tile", () => {
    const plan = { bytes: 288, original: [tensor(Q4_0, 32, 7)] };
    // Two three-row tiles and one single-row tile. Rounding just the whole tensor misses four bytes.
    assert.equal(checkPairedScaleBudget(plan, { gpuLimit: 420 }, () => 3), 288 + 56 + 56 + 20);
    assert.throws(() => checkPairedScaleBudget(plan, { gpuLimit: 416 }, () => 3), /GPU weight cache/);
    assert.throws(() => checkPairedScaleBudget(plan, { gpuLimit: 420 }, () => 0), /tile limit/);
});

test("paired preparation uses original tiles, including a short tail, and releases only the new buffers", async (t) => {
    const { device, calls, buffers, modules } = await fixture(t);
    const signal = new AbortController().signal;
    const down = tensor(Q4_0, 1024, 7), original = [{}, {}, {}];
    const plan = { down: [down], stride: 576, blocks: 32, bytes: 7 * 576 };
    const cache = { async useResidentBatch(batch, submit) {
        assert.deepEqual(batch, [{ tensor: down, rows: 7, stride: 576, tile: 3 }]);
        submit([original]);
        return true;
    } };
    let waits = 0;
    device.queue.onSubmittedWorkDone = async () => { waits++; };
    const paired = await preparePairedScales(device, cache, () => 3, plan, signal);
    assert.equal(waits, 1);
    assert.deepEqual(modules, ["gemma4-paired.wgsl"]);
    assert.equal(paired.pipeline.name, "gemma_paired_down");
    assert.equal(paired.setup.tiles, 3);
    assert.equal(paired.setup.bytes, plan.bytes);
    assert.deepEqual(calls.map((c) => c.x), [3, 3, 1]);
    assert.deepEqual(buffers.map((b) => b.size), [3 * 576, 3 * 576, 576]);
    for (const [i, call] of calls.entries()) {
        assert.equal(call.name, "gemma_pair_scales");
        assert.deepEqual(call.constants, { blocks: 32 });
        assert.equal(call.resources[0].buffer, original[i]);
        assert.equal(call.resources[1].buffer, paired.weights.get(down)[i]);
    }
    paired.destroy();
    paired.destroy();
    assert.equal(paired.weights.size, 0);
    assert.ok(buffers.every((b) => b.destroyed === 1));
});

test("paired setup stops on cancellation, cache loss or failed allocation without retaining partial copies", async (t) => {
    const { device, buffers, modules } = await fixture(t, { tiled: true });
    const plan = { down: Array.from({ length: 5 }, () => tensor(Q4_0, 512, 1)), stride: 288, blocks: 16, bytes: 1440 };
    for (const mode of ["cancel", "evict", "fail"]) {
        const controller = new AbortController();
        let batches = 0;
        const cache = { async useResidentBatch(batch, submit) {
            if (++batches === 2) {
                if (mode === "evict") return false;
                throw Error("failed allocation");
            }
            assert.equal(batch.length, 4);
            submit(batch.map(() => [{}]));
            return true;
        } };
        device.queue.onSubmittedWorkDone = async () => { if (mode === "cancel") controller.abort(); };
        await assert.rejects(preparePairedScales(device, cache, () => 4, plan, controller.signal),
            mode === "cancel" ? /aborted/ : mode === "evict" ? /left the GPU/ : /failed allocation/);
        assert.equal(batches, mode === "cancel" ? 1 : 2);
        assert.ok(buffers.every((b) => b.destroyed === 1));
    }
    assert.ok(modules.includes("gemma4-paired-subgroup.wgsl"));
});

test("Fixed Q4 requires compatible down projections and an eligible first layer", async (t) => {
    const { device } = await fixture(t);
    const down = tensor(Q4_0, 96, 32), other = tensor(Q8_0, 32, 96);
    const model = { shape: { hidden: 96, embedding: 32, sliding: [true] },
        layers: [{ tensor: (id) => id === "ffn_down" ? down : other }] };
    const plan = () => fixedQ4Plan(model, device.limits, { gpuLimit: 65536 }, () => 3);
    assert.equal(plan().blocks, 3);
    other.type = F16;
    assert.throws(plan, /first layer/);
    other.type = Q8_0;
    down.type = Q8_0;
    assert.throws(plan, /Q4_0 FFN down/);
    down.type = Q4_0;
    down.columns = 64;
    assert.throws(plan, /Q4_0 FFN down/);
    down.columns = model.shape.hidden = 95;
    assert.throws(plan, /32 columns/);
    device.limits.maxComputeWorkgroupStorageSize = 256;
    assert.throws(plan, /512 bytes/);
});

for (const tiled of [false, true]) test(`Fixed Q4 specializes the ${tiled ? "subgroup" : "portable"} shader without weight copies`, async (t) => {
    const { device, modules, builds, buffers, calls, copies } = await fixture(t, { tiled });
    const signal = new AbortController().signal;
    const plan = { blocks: 480, columns: 15360, rows: 3840 };
    await assert.rejects(prepareFixedQ4(device, plan, AbortSignal.abort()), /aborted/);
    assert.deepEqual(modules, []);
    const first = await prepareFixedQ4(device, plan, signal);
    const next = await prepareFixedQ4(device, plan, signal);
    assert.equal(first.pipeline, next.pipeline);
    assert.deepEqual(first.pipeline.constants, { blocks: 480 });
    assert.equal(first.projection, "fixedQ4Down");
    assert.equal(first.setup.extraWeightBytes, 0);
    assert.equal(first.weights, undefined);
    assert.deepEqual(modules, [tiled ? "gemma4-paired-subgroup.wgsl" : "gemma4-paired.wgsl"]);
    assert.deepEqual(builds, ["gemma_fixed_q4_down"]);
    assert.equal(buffers.length + calls.length + copies.length, 0);
});

test("two-row FFN prefill reuses the gate buffer and rounds each odd tile independently", async (t) => {
    const seen = [], gemmaBenchmark = { variant: { ffnRows: 2 }, projection: (kind) => seen.push(kind) };
    const limit = 54 * 11;
    const { kernels, calls, builds } = await fixture(t, { gemmaBenchmark, gemmaTileLimit: limit });
    const tensors = [tensor(Q4_0), tensor(Q4_0), tensor(Q4_0, 160, 96)];
    for (const batch of [8, 24, 33, 49, 52, 95, 96, 192]) {
        await kernels.gemmaFfn(...tensors, input(batch));
        const gate = calls[0].output;
        for (const [index, matrix] of tensors.entries()) {
            const tile = Math.floor(limit / flashRowBytes(matrix.type, matrix.columns));
            for (let first = 0; first < matrix.rows; first += tile) {
                const { name, x, y, input, output, span } = calls.shift();
                assert.equal(name, "gemma_ffn_pairs");
                assert.equal(x, Math.ceil(Math.min(tile, matrix.rows - first) / 2));
                assert.equal(y, Math.ceil(batch / 8));
                assert.deepEqual(span.slice(0, 3), [+(index === 1), first, matrix.rows]);
                assert.equal(index === 2 ? input : output, gate);
            }
        }
        assert.equal(calls.length, 0);
    }
    assert.deepEqual(builds, ["gemma_ffn_pairs"]);
    assert.deepEqual([...new Set(seen)], ["ffnPairs"]);
});

test("FFN row comparison leaves attention, mixed FFNs, short tails and decode on their normal paths", async (t) => {
    const gemmaBenchmark = { variant: { ffnRows: 2 }, projection() {} };
    for (const tiled of [false, true]) {
        const { kernels, calls } = await fixture(t, { tiled, gemmaBenchmark });
        const ffn = (batch, type = Q4_0) => kernels.gemmaFfn(tensor(Q4_0), tensor(type), tensor(Q4_0, 160, 96), input(batch));
        const names = () => calls.splice(0).map((c) => c.name);
        gemmaBenchmark.variant = { ffnRows: 2 };
        await kernels.gemmaMatvec(tensor(Q4_0), input(52));
        const regular = tiled ? "gemma_packed_prefill" : "gemma_packed_eight";
        assert.deepEqual(names(), [regular]);
        await ffn(52, Q8_0);
        const normal = tiled ? [regular, regular, "gemma_geglu", regular] : [regular, regular, regular];
        assert.deepEqual(names(), normal);
        for (const batch of [1, 7, 9, 17, 31]) {
            await ffn(batch);
            assert.deepEqual(names(), tiled && batch >= 8 ? normal : Array(3).fill(batch === 1 ? "gemma_packed_decode" : "gemma_packed"));
        }
        for (const ffnRows of [2, 1, undefined]) {
            gemmaBenchmark.variant = { ffnRows };
            await ffn(52);
            assert.deepEqual(names(), ffnRows ? Array(3).fill(ffnRows === 2 ? "gemma_ffn_pairs" : "gemma_packed_eight") : normal);
        }
    }
});
