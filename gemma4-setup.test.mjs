import assert from "node:assert/strict";
import { test } from "node:test";
import { createGemmaParameters, gemmaParameterBudget, gemmaShaders } from "./gemma4-setup.js";
import { gemmaShape } from "./gemma4-weights.js";
import { WebGpuMemoryError } from "./gpu-dispatch.js";

globalThis.GPUBufferUsage ??= { STORAGE: 128, UNIFORM: 64, COPY_DST: 8 };

function mockDevice() {
    return {
        createBuffer(options) {
            return { ...options, destroyed: 0, destroy() { this.destroyed++; } };
        },
        queue: { writeBuffer(buffer, offset, data) {
            assert.equal(offset, 0);
            assert.equal(buffer.size, data.byteLength);
            buffer.data = data.slice();
        } },
        createShaderModule({ code }) {
            return { code, getCompilationInfo: async () => ({ messages: [] }) };
        },
        createComputePipelineAsync: async ({ compute }) => compute,
    };
}
const weights = { stats: () => ({ gpuLimit: 1024 }) };
const temporary = (data, usage) => ({ temporary: true, data, usage });

test("Gemma shader builds are shared in flight and isolated by device, module, entry and constants", async (t) => {
    const fetches = t.mock.method(globalThis, "fetch", async (url) => ({ ok: true, text: async () => url.pathname }));
    const device = mockDevice(), shaders = gemmaShaders(device);
    const compile = (constants) => gemmaShaders(device).pipeline("attention", "tiles", constants);
    const first = compile({ rows: 32, heads: 16 });
    assert.equal(first, compile({ heads: 16, rows: 32 }));
    const pipeline = await first;
    assert.equal(pipeline, await compile({ rows: 32, heads: 16 }));
    assert.notEqual(pipeline, await compile({ rows: 16, heads: 16 }));
    const other = await shaders.pipeline("attention", "merge");
    assert.equal(other.module, pipeline.module);
    assert.equal(other.module, await shaders.module("attention"));
    assert.notEqual(other.module, (await shaders.pipeline("subgroup", "merge")).module);
    assert.notEqual(other.module, await gemmaShaders(mockDevice()).module("attention"));
    assert.equal(fetches.mock.callCount(), 3);
});

test("Gemma shader fetch and pipeline failures can be retried without rebuilding successful modules", async (t) => {
    let requests = 0, builds = 0;
    t.mock.method(globalThis, "fetch", async () => ({
        ok: ++requests > 1, status: 503, text: async () => "shader",
    }));
    const device = mockDevice();
    device.createComputePipelineAsync = async ({ compute }) => {
        if (++builds === 1) throw new Error("pipeline failed");
        return compute;
    };
    const compile = () => gemmaShaders(device).pipeline("resident", "gemma_norm");
    await assert.rejects(compile(), /HTTP 503/);
    await assert.rejects(compile(), /pipeline failed/);
    assert.equal((await compile()).entryPoint, "gemma_norm");
    assert.equal(requests, 2);
    assert.equal(builds, 2);
});

test("fused prefill and decode share immutable scales and masks only for the same owner", () => {
    const cache = createGemmaParameters(mockDevice(), weights);
    const prefill = cache.bind(temporary), decode = cache.bind(temporary);
    const layer = {}, q = Float32Array.of(1, 2), k = Float32Array.of(3, 4);
    const model = { shape: { vocab: 65 }, suppressed: [0, 31, 33, 64] };
    const v = prefill.vector(q), scale = prefill.qk(layer, q, k), mask = decode.mask(model);
    assert.equal(decode.vector(q), v);
    assert.equal(decode.qk(layer, q, k), scale);
    assert.equal(cache.bind(temporary).mask(model), mask);
    assert.deepEqual([...scale.data], [1, 2, 3, 4]);
    assert.deepEqual([...mask.data], [0x80000001, 2, 1]);
    assert.deepEqual(cache.stats(), { bytes: 36, hits: 3, reusedBytes: 36, disabled: false });
    assert.notEqual(decode.vector(q.slice()), v);
    assert.notEqual(decode.qk({}, q, k), scale);
    assert.notEqual(decode.mask({ ...model, suppressed: [] }), mask);
    assert.equal(decode.qk(undefined, q, k).temporary, true);
});

test("Gemma uniforms match by exact words and build projection tables only on a miss", () => {
    const fixed = createGemmaParameters(mockDevice(), weights).bind(temporary);
    const view = Float32Array.of(10, -0, 1, 0, 0, 20).subarray(1, 5);
    const uniform = fixed.uniform(view);
    assert.equal(fixed.uniform(Uint32Array.of(0x80000000, 0x3f800000, 0, 0)), uniform);
    assert.notEqual(fixed.uniform(Float32Array.of(0, 1, 0, 0)), uniform);
    assert.notEqual(fixed.vector(view), uniform);
    const table = fixed.table("spans:4:2", () => new Uint32Array(128));
    assert.equal(fixed.table("spans:4:2", assert.fail), table);
    assert.notEqual(fixed.table("spans:4:4", () => new Uint32Array(64)), table);
});

test("parameter limits use temporary buffers without evicting live bindings", () => {
    const cache = createGemmaParameters(mockDevice(), weights, 16);
    const fixed = cache.bind(temporary), data = new Float32Array(4);
    const kept = fixed.vector(data);
    assert.equal(fixed.uniform(data).temporary, true);
    assert.equal(fixed.vector(data), kept);
    assert.equal(kept.destroyed, 0);
    assert.equal(cache.stats().bytes, 16);
    const many = createGemmaParameters(mockDevice(), weights).bind(temporary);
    for (let i = 0; i < 1024; i++) assert.equal(many.vector(data.slice()).size, 16);
    assert.equal(many.vector(data).temporary, true);
    assert.equal(createGemmaParameters(mockDevice()).bind(temporary).vector(data).temporary, true);
});

test("shrinking the weight budget drops parameters and releasing the GPU cache stops retention", () => {
    let gpuLimit = 1024;
    const cache = createGemmaParameters(mockDevice(), { stats: () => ({ gpuLimit }) });
    const data = Float32Array.of(3, 4, 5, 6), fixed = cache.bind(temporary);
    const a = fixed.vector(data), b = fixed.uniform(data);
    cache.checkBudget();
    assert.equal(fixed.vector(data), a);
    gpuLimit /= 2;
    cache.checkBudget();
    assert.equal(a.destroyed, 1);
    assert.equal(b.destroyed, 1);
    assert.equal(cache.stats().bytes, 0);
    const c = fixed.vector(data);
    assert.notEqual(c, a);
    gpuLimit = 0;
    cache.checkBudget();
    assert.equal(c.destroyed, 1);
    assert.equal(fixed.vector(data).temporary, true);
});

test("failed setup drops suspect buffers and only GPU memory errors disable retention", () => {
    const cache = createGemmaParameters(mockDevice(), weights);
    const fixed = cache.bind(temporary), data = new Float32Array(4);
    const first = fixed.vector(data);
    cache.clear(new Error("validation"));
    assert.equal(first.destroyed, 1);
    const second = fixed.vector(data);
    cache.clear(new WebGpuMemoryError());
    cache.clear();
    assert.equal(second.destroyed, 1);
    assert.equal(cache.stats().disabled, true);
    assert.equal(cache.stats().bytes, 0);
    assert.equal(fixed.vector(data).temporary, true);
});

test("the 12B norm scales and suppression mask fit the parameter budget", () => {
    const cache = createGemmaParameters(mockDevice(), weights);
    const fixed = cache.bind(assert.fail);
    for (const local of gemmaShape.sliding) {
        const scale = new Float32Array(gemmaShape.widths[+local]);
        fixed.qk({}, scale, scale);
        for (let i = 0; i < 4; i++) fixed.vector(new Float32Array(gemmaShape.embedding));
    }
    fixed.vector(new Float32Array(gemmaShape.embedding));
    fixed.mask({ shape: gemmaShape, suppressed: [] });
    assert.ok(cache.stats().bytes < gemmaParameterBudget);
});
