// DevTools only. Exercise two real generateGemma calls per trial, including
// tokenization and warm session reuse. No uploaded files or chat state.
import { createFlashKernels } from "./flash-kernels.js";
import { loadModel } from "./flash-weights.js";
import { createGemmaAttention } from "./gemma4-attention.js";
import { generateGemma } from "./gemma4-engine.js";
import { makeGemmaFixture } from "./gemma4-fixture.js";
import { createWeightCache } from "./weight-cache.js";

function maxError(a, b) {
    return a.reduce((max, value, i) => value === b[i] ? max : Math.max(max, Math.abs(value - b[i])), 0);
}

export async function traceGemmaReply({ runs = 4, gpuLimit = 4 * 1024 ** 2 } = {}) {
    if (!Number.isSafeInteger(runs) || runs < 1) throw new Error("Choose a positive run count.");
    const { file, shape } = makeGemmaFixture();
    const model = await loadModel(file, shape);
    // Random byte tokens often decode as replacement characters. Constrain
    // both turns to printable symbols so the synthetic reply can round-trip.
    model.suppressed = model.tokens.flatMap((piece, id) => /^[a-zA-Z!]$/.test(piece) ? [] : [id]);
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error("A WebGPU adapter is required.");
    const device = await adapter.requestDevice();
    const signal = new AbortController().signal;
    try {
        const cache = createWeightCache(device, { gpuLimit, ramLimit: 4 * 1024 ** 2 }, { signal });
        const kernels = await createFlashKernels(device, signal, cache);
        kernels.gemmaAttention = await createGemmaAttention(device, signal);
        const trials = [], references = new Map();
        const modes = ["off", "exact", "markers-only", "markers"];
        let opening;
        for (let round = 0; round <= runs; round++) {
            const shift = Math.floor((round % (2 * modes.length)) / 2);
            const order = modes.slice(shift).concat(modes.slice(0, shift));
            if (round % 2) order.reverse();
            for (const mode of order) {
                const messages = [{ role: "user", content: "hello ".repeat(5) }];
                const options = { promptCache: {}, gemmaReplyKv: mode, signal, messages };
                const fileBytes = cache.stats().fileBytes;
                let content = "";
                const start = performance.now();
                const first = await generateGemma(kernels, model, {
                    ...options, maxTokens: 64, onToken({ text }) { content += text; },
                });
                const openingMs = performance.now() - start;
                opening ??= content;
                if (content !== opening || first.generated !== 64) throw new Error("Opening reply changed.");
                messages.push({ role: "assistant", content }, { role: "user", content: "What next?" });

                const ids = [];
                let logits, prefill, prefillMs, ttftMs;
                const follow = performance.now();
                const result = await generateGemma(kernels, model, {
                    ...options, maxTokens: 4,
                    onPrefillStart() { prefill = performance.now(); },
                    onPrefillEnd() { prefillMs = performance.now() - prefill; },
                    onPromptLogits(row) { logits = row; },
                    onToken({ id }) {
                        if (id === undefined) return;
                        ttftMs ??= performance.now() - follow;
                        ids.push(id);
                    },
                });
                const followMs = performance.now() - follow;
                const hidden = options.promptCache.prefix.hidden;
                if (!round) references.set(mode, { ids, logits, hidden });
                const control = references.get(result.keepEmptyThought ? "markers-only" : "off");
                const main = references.get("off");
                const logitError = maxError(logits, control.logits);
                const hiddenError = maxError(hidden, control.hidden);
                if (ids.length !== 4 || ids.join() !== control.ids.join() || !(Math.max(logitError, hiddenError) < 2e-5)) {
                    throw new Error("Reply reuse diverged from its same-template control.");
                }
                const reused = result.reusedPromptTokens ?? 0;
                trials.push({
                    mode, round, openingMs, prefillMs, ttftMs, followMs, reused, fresh: result.promptTokens - reused,
                    replyTokensReused: result.reusedReplyTokens ?? 0, ids, logitError, hiddenError,
                    matchesStandard: ids.join() === main.ids.join(), standardLogitError: maxError(logits, main.logits),
                    fileBytes: cache.stats().fileBytes - fileBytes,
                    partialSteps: result.partialSteps ?? 0, residentSteps: result.residentSteps ?? 0,
                });
            }
        }
        const { vendor, architecture, isFallbackAdapter } = adapter.info;
        return { vendor, architecture, isFallbackAdapter, gpuLimit, trials };
    } finally {
        device.destroy();
    }
}
