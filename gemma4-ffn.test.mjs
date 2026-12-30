import assert from "node:assert/strict";
import { test } from "node:test";
import { createFlashKernels, flashRowBytes, prepareGemmaHead, F16, Q4_0, Q8_0 } from "./flash-kernels.js";
import { createGemmaAttention } from "./gemma4-attention.js";
import { computeShader } from "./gpu-dispatch.js";

globalThis.GPUBufferUsage ??= { STORAGE: 128, UNIFORM: 64, COPY_DST: 8, COPY_SRC: 4, MAP_READ: 1 };
globalThis.GPUMapMode ??= { READ: 1 };

// Record actual dispatches, resources and aligned span offsets. Numerical
// validation of WGSL lives in the browser's Gemma self-test.
async function fixture(t, { tiled = false, gemmaTileLimit, limits, gemmaBenchmark } = {}) {
    const calls = [], buffers = [], modules = [], builds = [];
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
            return { name: compute.entryPoint, getBindGroupLayout: () => ({}) };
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
                copyBufferToBuffer() {}, finish() {},
                beginComputePass() {
                    let name, resources;
                    return {
                        setPipeline(pipeline) { name = pipeline.name; },
                        setBindGroup(index, entries) { resources = entries; },
                        dispatchWorkgroups(x, y = 1) {
                            const last = resources.at(-1);
                            const span = last.size === 16 ? [...new Uint32Array(last.buffer.data, last.offset, 4)] : null;
                            calls.push({ name, x, y, span, input: resources[1].buffer, output: resources[2]?.buffer });
                        },
                        end() {},
                    };
                },
            };
        },
    };
    const kernels = await createFlashKernels(device, undefined, null, { gemmaTileLimit, gemmaBenchmark });
    return { device, kernels, calls, buffers, modules, builds };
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
        assert.equal((await fixture(t, { tiled })).kernels.gemmaPrefillRows, 96);
        for (const limits of [{ maxBufferSize: 8 * 1024 ** 2 }, { maxStorageBufferBindingSize: 8 * 1024 ** 2 },
            { maxComputeWorkgroupsPerDimension: 8192 }, { maxComputeInvocationsPerWorkgroup: 64 },
            { maxComputeWorkgroupSizeX: 64 }]) {
            assert.equal((await fixture(t, { tiled, limits })).kernels.gemmaPrefillRows, undefined);
        }
    }
});

test("portable projections select scalar, eight-token and tail kernels without over-dispatching", async (t) => {
    const { kernels, calls, buffers } = await fixture(t);
    for (const type of [Q4_0, Q8_0]) {
        for (const batch of [1, 2, 4, 7, 8, 9, 15, 16, 31, 32, 33, 34, 35, 36, 37, 38, 39, 73, 95, 96]) {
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
