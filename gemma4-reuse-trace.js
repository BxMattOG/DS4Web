// DevTools diagnostic. Alternate builds on one device with separate weight
// caches. The optional control supplies createFlashKernels and generateGemma.
import { createFlashKernels } from "./flash-kernels.js";
import { loadModel } from "./flash-weights.js";
import { createGemmaAttention } from "./gemma4-attention.js";
import { generateGemma } from "./gemma4-engine.js";
import { makeGemmaFixture } from "./gemma4-fixture.js";
import { createWeightCache } from "./weight-cache.js";

function counts() {
    return { buffers: 0, bytes: 0, groups: 0, submits: 0 };
}

export async function traceGemmaReuse({ control, gpuLimit = 0, runs = 10, maxTokens = 9,
    half = false, windowBytes = 1024, tileBytes = 512 } = {}) {
    if (![gpuLimit, runs, maxTokens, windowBytes, tileBytes].every(Number.isSafeInteger) ||
        gpuLimit < 0 || runs < 1 || maxTokens < 3 || windowBytes < 0 || tileBytes < 64) {
        throw new Error("Invalid Gemma reuse trace settings.");
    }
    const { file, shape } = makeGemmaFixture();
    const signal = new AbortController().signal;
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error("A WebGPU adapter is required.");
    const device = await adapter.requestDevice();
    const { vendor, architecture, isFallbackAdapter } = adapter.info;
    try {
        const builds = [], trials = [];
        let phase, headRows;
        async function add(version, runtime) {
            const model = await loadModel(file, shape);
            const cache = createWeightCache(device, { gpuLimit, ramLimit: 4 * 1024 ** 2 }, { signal, streamWindowBytes: windowBytes });
            const kernels = await runtime.createFlashKernels(device, signal, cache, { gemmaTileLimit: tileBytes });
            kernels.gemmaAttention = await createGemmaAttention(device, signal);
            const project = kernels.gemmaMatvec;
            kernels.gemmaMatvec = async (tensor, inputs) => {
                const rows = await project(tensor, inputs);
                if (tensor.rows === shape.vocab) headRows.push(...rows);
                return rows;
            };
            builds.push({ version, model, cache, kernels, generate: runtime.generateGemma });
        }
        if (control) await add("control", control);
        await add("candidate", { createFlashKernels, generateGemma });
        const allocate = device.createBuffer.bind(device), bind = device.createBindGroup.bind(device);
        const submit = device.queue.submit.bind(device.queue);
        device.createBuffer = (options) => {
            phase.buffers++;
            phase.bytes += options.size;
            return allocate(options);
        };
        device.createBindGroup = (options) => {
            phase.groups++;
            return bind(options);
        };
        device.queue.submit = (commands) => {
            phase.submits++;
            submit(commands);
        };
        async function measure({ version, model, cache, kernels, generate }, run) {
            const stage = run === 0 ? "cold" : run === 1 ? "warmup" : "warm";
            const trial = { version, stage, run, prefill: counts(), head: counts(), setup: counts(), decode: counts(), ids: [], tokenMs: [] };
            const before = cache.stats();
            headRows = [];
            phase = trial.prefill;
            const start = performance.now();
            const result = await generate(kernels, model, {
                messages: [{ role: "user", content: "hello" }], maxTokens, signal, promptCache: {}, gemmaHalfKv: half,
                onPrefillEnd() {
                    trial.prefillMs = performance.now() - start;
                    phase = trial.head;
                },
                onToken({ id }) {
                    if (id === undefined) return;
                    trial.tokenMs.push(performance.now() - start);
                    trial.ids.push(id);
                    phase = trial.ids.length === 1 ? trial.setup : trial.decode;
                },
            });
            trial.totalMs = performance.now() - start;
            trial.firstMs = trial.tokenMs[0];
            trial.stepMs = (trial.tokenMs.at(-1) - trial.tokenMs[1]) / (maxTokens - 2);
            trial.mode = result.partialLayers ? "partial" : result.residentSteps ? "full" : "paged";
            trial.promptTokens = result.promptTokens;
            trial.headRows = headRows.length;
            const after = cache.stats();
            for (const key of ["gpuHits", "ramHits", "streamBytes", "fileBytes"]) trial[key] = after[key] - before[key];
            if (trial.ids.length !== maxTokens || headRows.length !== (trial.mode === "full" ? 1 : maxTokens) ||
                (run && trial.fileBytes)) throw new Error("Unexpected Gemma trace result.");
            trials.push(trial);
            return trial;
        }
        for (let run = 0; run < runs + 2; run++) {
            let first, reference;
            for (const build of run % 2 ? [...builds].reverse() : builds) {
                const trial = await measure(build, run);
                first ??= trial;
                reference ??= headRows;
                if (trial.mode !== trials[0].mode || trial.ids.join() !== trials[0].ids.join() ||
                    headRows.some((row, i) => row.length !== shape.vocab || row.some((x, j) => x !== reference[i][j]))) {
                    throw new Error("Gemma decode mode, greedy IDs or vocabulary projections changed.");
                }
                if (["gpuHits", "ramHits", "streamBytes", "fileBytes"].some((key) => trial[key] !== first[key]) ||
                    ["prefill", "head", "setup", "decode"].some((key) => trial[key].submits !== first[key].submits)) {
                    throw new Error("Gemma weight traffic or submissions changed.");
                }
            }
        }
        return { vendor, architecture, isFallbackAdapter, gpuLimit, half, windowBytes, tileBytes, maxTokens, vocab: shape.vocab, trials };
    } finally { device.destroy(); }
}
