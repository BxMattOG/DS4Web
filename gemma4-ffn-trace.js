// DevTools benchmark for a complete packed Gemma feed-forward block.
// Both revisions share warm weights on one portable device isolated from chat.
// The optional control is createFlashKernels from another checkout.
import { createFlashKernels, flashRowBytes, Q4_0, Q8_0 } from "./flash-kernels.js";
import { gemmaBatchEnd } from "./gemma4-engine.js";
import { gemmaShape } from "./gemma4-weights.js";
import { createWeightCache } from "./weight-cache.js";

function matrix(name, type, columns, rows, seed) {
    const stride = flashRowBytes(type, columns), bytes = new Uint8Array(stride * rows);
    const block = type === Q4_0 ? 18 : 34;
    for (let i = 0; i < bytes.length; i += block) {
        bytes[i + 1] = type === Q4_0 ? 0x1c : 0x0c;
        for (let j = 2; j < block; j++) {
            seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
            bytes[i + j] = seed >>> 24;
        }
    }
    return { name, type, columns, rows, readRows: async (start, count) =>
        bytes.subarray(start * stride, (start + count) * stride) };
}

export async function traceGemmaFfn({ control, fullSize = false, q8 = false, streamed = false, chunked = false, reuse = false,
    batches = fullSize ? [1, 8] : [1, 8, 32], runs = 6 } = {}) {
    if (!Number.isSafeInteger(runs) || runs < 1 || !batches.length ||
        batches.some((n) => !Number.isSafeInteger(n) || n < 1)) {
        throw new Error("Provide positive integer batch sizes and a positive run count.");
    }
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error("A WebGPU adapter is required.");
    const device = await adapter.requestDevice();
    const columns = gemmaShape.embedding, hidden = fullSize ? gemmaShape.hidden : 512;
    const type = q8 ? Q8_0 : Q4_0, weightBytes = 3 * hidden * flashRowBytes(type, columns);
    const signal = new AbortController().signal;
    const results = [], versions = [];
    try {
        const cache = createWeightCache(device, {
            gpuLimit: streamed ? 0 : weightBytes, ramLimit: streamed ? weightBytes : 0,
        }, { signal });
        // Even the reduced fixture needs several tiles to exercise the stream.
        const options = streamed && !fullSize ? { gemmaTileLimit: 512 * 1024 } : {};
        versions.push(["candidate", await createFlashKernels(device, signal, cache, options)]);
        if (control) versions.unshift(["control", await control(device, signal, cache, options)]);
        if (reuse) for (const [, kernels] of versions) kernels.beginGemmaProjections?.();
        const tensors = [matrix("ffn_gate", type, columns, hidden, 31), matrix("ffn_up", type, columns, hidden, 71),
            matrix("ffn_down", type, hidden, columns, 83)];
        const submit = device.queue.submit.bind(device.queue);
        const create = device.createBuffer.bind(device);
        let submits, storageBytes;
        device.queue.submit = (commands) => {
            submits++;
            submit(commands);
        };
        device.createBuffer = (options) => {
            if (options.usage & GPUBufferUsage.STORAGE) storageBytes += options.size;
            return create(options);
        };
        for (const batch of batches) {
            const inputs = Array.from({ length: batch }, (_, j) =>
                Float32Array.from({ length: columns }, (_, i) => Math.sin(i * 0.27 + j)));
            let reference;
            // Warm up both paths. Alternate first position on each measured pair.
            for (let run = 0; run <= runs; run++) {
                for (const [version, kernels] of run % 2 ? versions : [...versions].reverse()) {
                    const cap = chunked ? kernels.gemmaPrefillRows ?? 32 : batch;
                    const chunks = [];
                    for (let first = 0; first < batch;) {
                        const end = gemmaBatchEnd(first, batch, new Map(), cap);
                        chunks.push(inputs.slice(first, end));
                        first = end;
                    }
                    submits = storageBytes = 0;
                    const before = cache.stats(), start = performance.now();
                    const out = [];
                    for (const chunk of chunks) out.push(...await kernels.gemmaFfn(...tensors, chunk));
                    const ms = performance.now() - start, after = cache.stats();
                    reference ??= out;
                    if (out.length !== batch || out.some((row, i) => row.length !== columns ||
                        row.some((value, j) => !Number.isFinite(value) || value !== reference[i][j]))) {
                        throw new Error(`Gemma FFN output changed at batch ${batch}, run ${run}.`);
                    }
                    if (!run) continue;
                    const gpuBytes = after.gpuHits - before.gpuHits, ramBytes = after.ramHits - before.ramHits;
                    const streamBytes = after.streamBytes - before.streamBytes;
                    const expected = weightBytes * chunks.length;
                    if ((streamed ? ramBytes : gpuBytes) !== expected || after.fileBytes !== before.fileBytes ||
                        streamBytes !== (streamed ? expected : 0)) {
                        throw new Error("Unexpected weight source for a warm Gemma FFN.");
                    }
                    results.push({ version, run, format: q8 ? "Q8_0" : "Q4_0", columns, hidden,
                        batch, chunks: chunks.map((rows) => rows.length), ms, submits, storageBytes, gpuBytes, ramBytes, streamBytes });
                }
            }
        }
        return results;
    } finally {
        if (reuse) for (const [, kernels] of versions) kernels.endGemmaProjections?.();
        device.destroy();
    }
}
