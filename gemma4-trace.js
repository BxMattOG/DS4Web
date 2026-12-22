// Optional DevTools experiment. No model files or chat state are used.
import { createFlashKernels } from "./flash-kernels.js";
import { loadModel } from "./flash-weights.js";
import { createGemmaAttention } from "./gemma4-attention.js";
import { generateGemma } from "./gemma4-engine.js";
import { makeGemmaFixture } from "./gemma4-fixture.js";
import { createWeightCache } from "./weight-cache.js";

export async function traceGemma({ fullDepth = false } = {}) {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error("A WebGPU adapter is required.");
    const { file, shape } = makeGemmaFixture({ fullDepth });
    const model = await loadModel(file, shape);
    // Keep the experiment on the portable kernel even on subgroup-capable devices.
    const device = await adapter.requestDevice();
    try {
        // Count only this disposable device's submit and map calls. Add no queue fences.
        let phase;
        const submit = device.queue.submit.bind(device.queue);
        device.queue.submit = (commands) => {
            if (phase) phase.submits++;
            submit(commands);
        };
        const create = device.createBuffer.bind(device);
        device.createBuffer = (options) => {
            const buffer = create(options);
            if (options.usage & GPUBufferUsage.MAP_READ) {
                const map = buffer.mapAsync.bind(buffer);
                buffer.mapAsync = (...args) => {
                    if (phase) phase.maps++;
                    return map(...args);
                };
            }
            return buffer;
        };

        const signal = new AbortController().signal;
        const results = [];
        let reference;
        // Each tiny sliding layer needs 5,184 bytes and each global layer needs 6,048.
        // The first 16 layers of the 48-layer schedule span two GPU submissions.
        const cases = fullDepth ? [[14 * 5184 + 2 * 6048, 16]]
            : [[0, 0], [6 * 1024, 1], [12 * 1024, 2], [4 * 1024 ** 2, "full"]];
        const content = fullDepth ? "hello" : "hello ".repeat(24);
        for (const [gpuLimit, prefix] of cases) {
            const cache = createWeightCache(device, { gpuLimit, ramLimit: 4 * 1024 ** 2 }, { signal });
            const kernels = await createFlashKernels(device, signal, cache);
            kernels.gemmaAttention = await createGemmaAttention(device, signal);
            const runs = ["cold", "warm"];
            if (prefix && prefix !== "full") runs.push("paged control");
            for (const run of runs) {
                // Keep the same warm weights and prefill kernels, changing only decode.
                const control = run === "paged control";
                const active = control ? { ...kernels, gemmaResident: null } : kernels;
                const ids = [], counts = {};
                function begin(name) {
                    phase = counts[name] = { submits: 0, maps: 0 };
                }
                const result = await generateGemma(active, model, {
                    signal, messages: [{ role: "user", content }], maxTokens: fullDepth ? 3 : 8,
                    onPrefillStart: () => begin("prefill"),
                    onPrefillEnd: () => begin("head"),
                    onToken({ id }) {
                        if (id === undefined) return;
                        if (!ids.length) begin("decode");
                        ids.push(id);
                    },
                });
                phase = undefined;
                reference ??= ids.join(",");
                if (ids.join(",") !== reference) throw new Error("Greedy token IDs changed between cache configurations.");
                const mode = result.residentSteps ? "full" : result.partialLayers ?? 0;
                const expected = control ? 0 : prefix;
                if (mode !== expected || (expected && (result.partialSteps ?? result.residentSteps) !== ids.length - 1)) {
                    throw new Error(`Unexpected Gemma decode path at ${gpuLimit} bytes (${run}).`);
                }
                results.push({ gpuLimit, run, ...result, ...counts });
            }
        }
        return results;
    } finally {
        device.destroy();
    }
}
