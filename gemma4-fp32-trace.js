// DevTools only. Serve unmodified baseline/ and candidate/ snapshots side by side.
// The two builds share a device but each has its own pipelines and weight cache.
async function prepare(base, device, signal) {
    const load = (file) => import(new URL(file, base));
    const [{ createFlashKernels }, { createGemmaAttention }, { loadModel }, { makeGemmaFixture },
        { generateGemma }, { createWeightCache }] = await Promise.all([
        "flash-kernels.js", "gemma4-attention.js", "flash-weights.js", "gemma4-fixture.js",
        "gemma4-engine.js", "weight-cache.js",
    ].map(load));
    const { file, shape } = makeGemmaFixture();
    const model = await loadModel(file, shape);
    const cache = createWeightCache(device, { gpuLimit: 6144, ramLimit: 4 * 1024 ** 2 }, { signal });
    const kernels = await createFlashKernels(device, signal, cache);
    // Match the reference build's batch boundaries and FP32 reduction order.
    kernels.gemmaPrefillRows = 32;
    kernels.gemmaAttention = await createGemmaAttention(device, signal);

    return async () => {
        // Keep weights warm but evaluate every prompt in full.
        const promptCache = {}, ids = [];
        let start, end, first, last;
        const result = await generateGemma(kernels, model, {
            signal, promptCache, messages: [{ role: "user", content: "hello ".repeat(24) }], maxTokens: 8,
            onPrefillStart() { start = performance.now(); },
            onPrefillEnd() { end = performance.now(); },
            onToken({ id }) {
                if (id === undefined) return;
                ids.push(id);
                if (ids.length === 1) first = performance.now();
                if (ids.length === 8) last = performance.now();
            },
        });
        if (result.promptTokens !== 73 || result.partialLayers !== 1 || result.partialSteps !== 7 || ids.length !== 8) {
            throw new Error("Expected a 73-token prompt, one resident layer and seven partial decode steps.");
        }
        // Compare all output IDs, the last prompt hidden row and live KV after timing.
        const { hidden, decoder } = promptCache.prefix;
        const data = [Uint32Array.from(ids), hidden];
        for (const history of decoder.histories) {
            if (history.half) throw new Error("Expected default FP32 KV.");
            const from = history.window ? Math.max(0, history.end - history.window) : 0;
            for (const [, values] of history.range(from, history.end)) data.push(values);
        }
        const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", await new Blob(data).arrayBuffer()));
        return { prefill: end - start, decode: last - first, digest };
    };
}

export async function traceGemmaFp32({ runs = 20, seed = 904, reverse = false } = {}) {
    if (!Number.isSafeInteger(runs) || runs < 2 || runs % 2) throw new Error("Choose a positive even pair count.");
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error("A WebGPU adapter is required.");
    const device = await adapter.requestDevice();
    try {
        const signal = new AbortController().signal;
        const paths = ["../baseline/", "./"].map((path) => new URL(path, import.meta.url));
        const builds = [], pairs = [], reference = [];
        for (const i of reverse ? [1, 0] : [0, 1]) builds[i] = await prepare(paths[i], device, signal);
        let candidateFirst = reverse;
        for (let run = 0; run <= runs; run++) {
            // Randomize the first pair of each block, then reverse for the next pair.
            if (run % 2) {
                seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
                candidateFirst = Boolean(seed >>> 31);
            } else if (run) candidateFirst = !candidateFirst;
            const times = [];
            for (const i of candidateFirst ? [1, 0] : [0, 1]) {
                const { digest, ...timing } = await builds[i]();
                // Cold weights can use a different FP32 reduction order. Compare
                // cold with cold and require a single digest for all warm runs.
                const expected = reference[run ? 1 : 0] ??= digest;
                if (digest.some((byte, j) => byte !== expected[j])) {
                    throw new Error("Gemma FP32 token IDs, hidden state or KV changed in pair " + run);
                }
                times[i] = timing;
            }
            if (run) pairs.push({ run, candidateFirst, baseline: times[0], candidate: times[1] });
        }
        const summary = ["prefill", "decode"].map((phase) => {
            const median = (key) => {
                const values = pairs.map((pair) => pair[key][phase]).sort((a, b) => a - b);
                return (values[runs / 2 - 1] + values[runs / 2]) / 2;
            };
            const ratios = pairs.map(({ baseline, candidate }) => candidate[phase] / baseline[phase]);
            const meanLog = ratios.reduce((sum, ratio) => sum + Math.log(ratio), 0) / runs;
            return { phase, baselineMedianMs: median("baseline"), candidateMedianMs: median("candidate"),
                pairedTimeChangePercent: 100 * Math.expm1(meanLog), slowerPairs: ratios.filter((x) => x > 1).length };
        });
        return { summary, pairs };
    } finally {
        device.destroy();
    }
}
