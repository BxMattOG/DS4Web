// DevTools diagnostic. Copy this file to the control checkout to time the
// same fixture from model load through the first token on a fresh device.
import * as flash from "./flash-kernels.js";
import { loadModel } from "./flash-weights.js";
import { createGemmaAttention } from "./gemma4-attention.js";
import { generateGemma } from "./gemma4-engine.js";
import { makeGemmaFixture } from "./gemma4-fixture.js";
import { createWeightCache } from "./weight-cache.js";

export async function traceGemmaStartup({ gpuLimit = 4 * 1024 ** 2, runs = 2 } = {}) {
    if (!Number.isSafeInteger(gpuLimit) || gpuLimit < 0 || !Number.isSafeInteger(runs) || runs < 1) {
        throw new Error("Choose a nonnegative GPU budget and a positive warm run count.");
    }
    const { file, shape } = makeGemmaFixture();
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error("A WebGPU adapter is required.");
    const device = await adapter.requestDevice();
    const { vendor, architecture, isFallbackAdapter } = adapter.info;
    const signal = new AbortController().signal;
    const trials = [];
    let trial, start;
    const now = () => performance.now() - start;
    try {
        const shader = device.createShaderModule.bind(device);
        device.createShaderModule = (options) => {
            trial.modules.push(options.label);
            return shader(options);
        };
        const compile = device.createComputePipelineAsync.bind(device);
        device.createComputePipelineAsync = async (options) => {
            const build = { name: options.compute.entryPoint, startMs: now() };
            trial.pipelines.push(build);
            const pipeline = await compile(options);
            build.endMs = now();
            return pipeline;
        };
        const submit = device.queue.submit.bind(device.queue);
        device.queue.submit = (commands) => {
            trial.submits++;
            submit(commands);
        };
        let model, cache, kernels;
        // The first repeat can compile fused prefill variants for newly cached weights.
        for (let run = 0; run < runs + 2; run++) {
            const stage = run === 0 ? "cold" : run === 1 ? "warmup" : "warm";
            trial = { stage, run, modules: [], pipelines: [], submits: 0, ids: [], tokenMs: [] };
            start = performance.now();
            if (!run) {
                model = await loadModel(file, shape);
                trial.modelMs = now();
                if (flash.prepareGemmaHead) void flash.prepareGemmaHead(device, model).catch(() => {});
                cache = createWeightCache(device, { gpuLimit, ramLimit: 4 * 1024 ** 2 }, { signal });
                kernels = await flash.createFlashKernels(device, signal, cache);
                kernels.gemmaAttention = await createGemmaAttention(device, signal);
                trial.setupMs = now() - trial.modelMs;
                const project = kernels.gemmaQkv;
                kernels.gemmaQkv = async (...args) => {
                    if (trial.qkvMs !== undefined) return project(...args);
                    const before = now();
                    const out = await project(...args);
                    trial.qkvMs = now() - before;
                    return out;
                };
            }
            const result = await generateGemma(kernels, model, {
                messages: [{ role: "user", content: "hello" }], maxTokens: 4, signal,
                onPromptLogits(row) { trial.logits = row; },
                onToken({ id }) {
                    if (id === undefined) return;
                    trial.tokenMs.push(now());
                    trial.ids.push(id);
                },
            });
            trial.totalMs = now();
            trial.firstMs = trial.tokenMs[0];
            trial.promptTokens = result.promptTokens;
            trial.mode = result.partialLayers ? "partial" : result.residentSteps ? "full" : "paged";
            // Cached weights can enable fused prefill, so compare warm rows
            // against the first repeat. Keep both rows for cross-build checks.
            const reference = trials[1];
            if (trial.ids.length !== 4 || trial.logits.length !== shape.vocab ||
                (run && (trial.ids.join() !== trials[0].ids.join() || trial.mode !== trials[0].mode)) ||
                (reference && trial.logits.some((x, i) => x !== reference.logits[i]))) {
                throw new Error("Gemma startup trace changed the decode path, IDs or warm logits.");
            }
            if (stage === "warm" && (trial.modules.length || trial.pipelines.length)) {
                throw new Error("Repeated Gemma generation rebuilt shaders.");
            }
            trials.push(trial);
        }
        // Preserve masked entries explicitly when serializing to JSON.
        const logits = trials.slice(0, 2).map((t) => Array.from(t.logits, (x) => x === -Infinity ? null : x));
        for (const trial of trials) delete trial.logits;
        return { vendor, architecture, isFallbackAdapter, gpuLimit, logits, trials };
    } finally { device.destroy(); }
}
