// DevTools diagnostic. Use a fresh device per weight budget so that even
// shader module and pipeline caches start cold. Never use a user's weights.
import { createFlashKernels } from "./flash-kernels.js";
import { loadModel } from "./flash-weights.js";
import { createGemmaAttention } from "./gemma4-attention.js";
import { generateGemma } from "./gemma4-engine.js";
import { makeGemmaFixture } from "./gemma4-fixture.js";
import { createWeightCache } from "./weight-cache.js";

function counters() {
    return { modules: 0, pipelines: 0, buffers: 0, bindings: 0, writes: 0, writeBytes: 0, submits: 0 };
}

async function measure(model, gpuLimit, content) {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error("A WebGPU adapter is required.");
    const device = await adapter.requestDevice();
    try {
        const signal = new AbortController().signal;
        const cache = createWeightCache(device, { gpuLimit, ramLimit: 4 * 1024 ** 2 }, { signal });
        const kernels = await createFlashKernels(device, signal, cache);
        kernels.gemmaAttention = await createGemmaAttention(device, signal);
        const results = [];
        let phase, stats;
        function count(target, method, field) {
            const original = target[method].bind(target);
            target[method] = (...args) => {
                phase[field]++;
                return original(...args);
            };
        }
        count(device, "createShaderModule", "modules");
        count(device, "createComputePipelineAsync", "pipelines");
        count(device, "createBuffer", "buffers");
        count(device, "createBindGroup", "bindings");
        count(device.queue, "submit", "submits");
        const write = device.queue.writeBuffer.bind(device.queue);
        device.queue.writeBuffer = (buffer, offset, data, start = 0, size) => {
            const unit = data.BYTES_PER_ELEMENT ?? 1;
            phase.writes++;
            phase.writeBytes += size === undefined ? data.byteLength - start * unit : size * unit;
            write(buffer, offset, data, start, size);
        };
        const initialize = kernels.gemmaResident;
        kernels.gemmaResident = async (...args) => {
            phase = stats.setup;
            const start = performance.now();
            const state = await initialize(...args);
            stats.setupMs = performance.now() - start;
            phase = stats.decode;
            return state;
        };
        for (let run = 0; run < 3; run++) {
            stats = { gpuLimit, run, prefill: counters(), setup: counters(), decode: counters(), ids: [] };
            phase = stats.prefill;
            let first;
            // Do the same prefill and initial scoring every time. No prefix cache.
            const result = await generateGemma(kernels, model, {
                messages: [{ role: "user", content }], maxTokens: 3, signal,
                onToken({ id }) {
                    if (id === undefined) return;
                    stats.ids.push(id);
                    if (stats.ids.length === 1) {
                        first = performance.now();
                        phase = stats.decode;
                    } else if (stats.ids.length === 2) stats.gapMs = performance.now() - first;
                },
            });
            stats.mode = result.partialLayers ?? (result.residentSteps ? "full" : "paged");
            stats.cache = kernels.gemmaSetupStats?.();
            if (stats.mode === "paged" || stats.ids.length !== 3 || (run && stats.mode !== results[0].mode)) {
                throw new Error("Unexpected Gemma setup trace path.");
            }
            if (run && stats.cache && (stats.setup.modules || stats.setup.pipelines || stats.setup.writes)) {
                throw new Error("The warm resident setup rebuilt pipelines or uploaded parameters.");
            }
            results.push(stats);
        }
        return results;
    } finally {
        device.destroy();
    }
}

export async function traceGemmaSetup({ fullDepth = false } = {}) {
    const { file, shape } = makeGemmaFixture({ fullDepth });
    const model = await loadModel(file, shape);
    const content = fullDepth ? "hello" : "hello ".repeat(24);
    const partial = await measure(model, fullDepth ? 14 * 5184 + 2 * 6048 : 6 * 1024, content);
    const full = await measure(model, 4 * 1024 ** 2, content);
    const results = [...partial, ...full];
    if (partial[0].mode !== (fullDepth ? 16 : 1) || full[0].mode !== "full" ||
        results.some(({ ids }) => ids.join() !== partial[0].ids.join())) {
        throw new Error("Gemma setup trace changed cache paths or greedy token IDs.");
    }
    return results;
}
