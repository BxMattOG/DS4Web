import assert from "node:assert/strict";
import { test } from "node:test";
import { F16, Q4_0 } from "./flash-kernels.js";
import { loadModel } from "./flash-weights.js";
import { decodeTilePlan } from "./gemma4-decode-tiles.js";
import { generateGemma } from "./gemma4-engine.js";
import { makeGemmaFixture } from "./gemma4-fixture.js";
import { createGemmaDecoder } from "./gemma4-layer.js";
import { planGemmaResident } from "./gemma4-resident.js";
import { gemmaLayouts, gemmaShape } from "./gemma4-weights.js";
import { WebGpuMemoryError } from "./gpu-dispatch.js";

const limits = { maxBufferSize: 256 * 1024 ** 2, maxStorageBufferBindingSize: 128 * 1024 ** 2,
    minStorageBufferOffsetAlignment: 256, maxComputeWorkgroupsPerDimension: 65535 };

async function fixture() {
    const { file, shape } = makeGemmaFixture();
    return loadModel(file, shape);
}

function plan(model, available, { end = 0, device = limits } = {}) {
    const histories = createGemmaDecoder({}, model).histories.map((h) => ({ ...h, end }));
    const cache = { useResidentBatch(batch, submit) {
        assert.equal(submit, undefined);
        return batch.every(available);
    } };
    return planGemmaResident(model, histories, model.context, device, cache, () => 128);
}

test("resident attention defaults to position 32 and guards all benchmark thresholds", () => {
    const histories = [{ width: 256, window: 1024 }, { width: 512, window: 0 }];
    const check = (capacity, override, pageRows = 512, max = 1024 ** 2, limit = 65535) =>
        decodeTilePlan({ capacity, pageRows, partialBytes: 33024 }, histories, 16, max, limit, override);
    for (const override of [undefined, null, 0, -1, 48, "128", 160]) {
        assert.equal(check(32, override).tiled, false);
        assert.equal(check(33, override).threshold, 32);
        assert.equal(check(33, override).tiled, true);
    }
    for (const threshold of [32, 64, 96, 128]) {
        assert.equal(check(threshold, threshold).tiled, false);
        const plan = check(threshold + 1, threshold);
        assert.equal(plan.threshold, threshold);
        assert.equal(plan.tiled, true);
        assert.equal(plan.tileScratchBytes, 16 * 33024);
        assert.equal(check(129, threshold, 511).tiled, false);
        assert.equal(check(129, threshold, 512, plan.tileScratchBytes - 1).tiled, false);
        assert.equal(check(129, threshold, 512, plan.tileScratchBytes, 4).tiled, false);
    }
    const fallback = (requested, isFallbackAdapter = true) => decodeTilePlan(
        { capacity: 52, pageRows: 512, partialBytes: 33024 }, histories, 16, 1024 ** 2, 65535, requested, { isFallbackAdapter });
    assert.equal(fallback(undefined, false).tiled, true);
    assert.equal(fallback().threshold, 128);
    assert.equal(fallback().tiled, false);
    assert.equal(fallback(32).tiled, true);
    assert.equal(fallback(128, false).tiled, false);
    const ring = decodeTilePlan({ capacity: 65, pageRows: 512, partialBytes: 0 }, histories.slice(0, 1), 16, 65536, 3, 64);
    assert.equal(ring.tiled, true);
    assert.equal(ring.tileScratchBytes, 3 * 258 * 16 * 4);
});

test("resident planning stops at the first missing projection and treats the head separately", async () => {
    const model = await fixture();
    const missing = (weight) => ({ tensor }) => tensor !== weight;
    assert.equal(await plan(model, missing(model.layers[0].tensor("ffn_down"))), null);
    const first = await plan(model, missing(model.layers[1].tensor("ffn_down")));
    assert.equal(first.layers, 1);
    assert.equal(first.plans.length, 7);
    assert.equal(first.full, false);
    assert.equal(first.partialBytes, 0); // Sliding attention only.
    const all = await plan(model, missing(model.head.tensor("token_embd")));
    assert.equal(all.layers, 2);
    assert.equal(all.plans.length, 13); // No separate V projection for global attention.
    assert.equal(all.full, false);
    const full = await plan(model, () => true);
    assert.ok(full.full);
    assert.equal(full.plans.at(-1).tensor, model.head.tensor("token_embd"));
});

test("incompatible projections, output formats and readback limits shorten the resident path", async () => {
    const model = await fixture();
    const floating = (weights) => ({ tensor: (id) => ({ ...weights.tensor(id), type: F16 }) });
    const cached = () => true;
    const mixed = await plan({ ...model, layers: [model.layers[0], floating(model.layers[1])] }, cached);
    assert.equal(mixed.layers, 1);
    assert.equal(await plan({ ...model, layers: [floating(model.layers[0]), model.layers[1]] }, cached), null);
    const untied = await plan({ ...model, tied: false, head: { tensor(id) {
        assert.equal(id, "output");
        return { type: F16 };
    } } }, cached);
    assert.equal(untied.layers, 2);
    assert.equal(untied.full, false);
    const device = { ...limits, maxBufferSize: 256 };
    assert.equal((await plan(model, cached, { device })).layers, 1);
    assert.equal(await plan(model, cached, { end: model.context }), null);
});

test("12B projection sizes and prompt KV independently bound the eligible layer count", async () => {
    // Use real layouts without allocating any weight buffers or KV pages.
    const { head, layers } = gemmaLayouts(gemmaShape);
    function packed(specs) {
        return { tensor(id) {
            const { dims: [columns, rows] } = specs.find((spec) => spec.id === id);
            return { columns, rows, type: Q4_0 };
        } };
    }
    const model = { shape: gemmaShape, context: gemmaShape.context, layers: layers.map(packed), head: packed(head), tied: true };
    let remaining = 2 * 1024 ** 3;
    const partial = await plan(model, ({ rows, stride }) => (remaining -= rows * stride) >= 0, { end: 4096 });
    assert.equal(partial.layers, 16);
    assert.equal(partial.full, false);
    assert.ok(partial.capacity > 4096);
    const long = await plan(model, () => true, { end: 12288 });
    assert.equal(long.layers, 47);
    assert.ok(long.capacity > 12288);
    assert.equal(long.full, false);
});

for (const failure of ["eviction", "capacity", "head OOM", "abort"]) {
    test(`partial decode handles ${failure} without committing or emitting a token twice`, async () => {
        const model = await fixture(), token = model.tokens.indexOf("!");
        const emitted = [], decodeLayers = [], events = [], promptCache = {};
        let steps = 0, destroyed = 0, failHead = false, samples = 0;
        const controller = new AbortController();
        const generation = generateGemma({
            gemmaMatvec(tensor, rows) {
                if (tensor !== model.head.tensor("token_embd")) return rows.map(() => new Float32Array(tensor.rows));
                if (failHead) {
                    failHead = false;
                    throw new WebGpuMemoryError("output allocation failed");
                }
                return rows.map(() => Float32Array.from({ length: tensor.rows }, (_, i) => i === token ? 20 : 0));
            },
            gemmaAttention: (queries) => queries,
            gemmaResident(_model, histories) {
                const [history] = histories;
                return {
                    prefixLayers: 1, kernel: "test", destroy() { destroyed++; },
                    capacity: failure === "capacity" ? history.end + 1 : model.context,
                    stepPrefix(id, position) {
                        assert.equal(id, token);
                        assert.ok(histories.every((h) => h.end === position));
                        if (++steps === 2) {
                            if (failure === "eviction") return null;
                            if (failure === "head OOM") failHead = true;
                            if (failure === "abort") controller.abort();
                        }
                        const zero = new Float32Array(history.stride / 2);
                        history.append(position, zero, zero);
                        return new Float32Array(model.shape.embedding);
                    },
                };
            },
        }, model, {
            messages: [{ role: "user", content: "hello" }], maxTokens: 4, signal: controller.signal, promptCache,
            temperature: 0.7, random() { samples++; return 0.4; },
            onToken: ({ id }) => emitted.push(id),
            onOptimization: (message) => events.push(message),
            onProgress({ stage, layer, layers }) {
                if (stage === "decode" && layer < layers) decodeLayers.push(layer);
            },
        });
        if (failure === "abort") {
            await assert.rejects(generation, { name: "AbortError" });
            assert.equal(promptCache.prefix, null);
            assert.deepEqual(emitted, [token, token]);
        } else {
            const result = await generation;
            assert.equal(result.partialSteps, 1);
            assert.equal(result.partialLayers, 1);
            assert.equal(result.residentSteps, undefined);
            assert.deepEqual(emitted, [token, token, token, token]);
            assert.equal(samples, 4);
            assert.deepEqual(decodeLayers, failure === "head OOM" ? [1, 1, 0, 1, 0, 1] : [1, 0, 1, 0, 1]);
            assert.ok(promptCache.prefix.decoder.histories.every((h) => h.end === result.promptTokens + 3));
            assert.match(events.join(" "), /paged decode/);
        }
        assert.equal(destroyed, 1);
    });
}
