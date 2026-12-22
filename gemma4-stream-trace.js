// DevTools experiment on a separate portable device. One synthetic Gemma 4
// 12B feed-forward block, with the production matrix and tile dimensions.
import { createFlashKernels, flashRowBytes, Q4_0 } from "./flash-kernels.js";
import { gemmaShape } from "./gemma4-weights.js";
import { createWeightCache } from "./weight-cache.js";

const MiB = 1024 ** 2;

export async function traceGemmaStreaming({ reverse = false } = {}) {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error("A WebGPU adapter is required.");
    const { embedding, hidden } = gemmaShape;
    const bytes = flashRowBytes(Q4_0, embedding) * hidden;
    // Each matrix reads the same deterministic pattern through distinct cache
    // keys. The File is memory-backed, so this cannot measure disk throughput.
    const data = new Uint8Array(bytes);
    for (let i = 0; i < bytes; i += 18) {
        data[i + 1] = 0x20;
        for (let j = 2; j < 18; j++) data[i + j] = ((i * 97 + j * 11) >>> 5) & 255;
    }
    const file = new File([data], "synthetic-ffn.bin");
    let counts;
    function tensor(name, columns, rows) {
        const stride = flashRowBytes(Q4_0, columns);
        return { name, columns, rows, type: Q4_0, async readRows(start, count) {
            counts.reads++;
            return new Uint8Array(await file.slice(start * stride, (start + count) * stride).arrayBuffer());
        } };
    }
    const gate = tensor("ffn_gate", embedding, hidden), up = tensor("ffn_up", embedding, hidden);
    const down = tensor("ffn_down", hidden, embedding);
    const signal = new AbortController().signal;
    const references = new Map(), results = [];
    const device = await adapter.requestDevice();
    try {
        const submit = device.queue.submit.bind(device.queue);
        device.queue.submit = (commands) => {
            counts.submits++;
            submit(commands);
        };
        const create = device.createBuffer.bind(device);
        device.createBuffer = (options) => {
            // At these dimensions every weight allocation exceeds 1 MiB,
            // while inputs, outputs, uniforms and activations are smaller.
            if (options.size >= MiB && options.usage & GPUBufferUsage.STORAGE) {
                counts.weightBuffers++;
                counts.allocatedBytes += options.size;
            }
            return create(options);
        };
        const done = device.queue.onSubmittedWorkDone.bind(device.queue);
        device.queue.onSubmittedWorkDone = () => {
            // The serial control awaits every queue drain immediately.
            if (counts.windowMiB) return done();
            const start = performance.now();
            counts.waits++;
            return done().then(() => { counts.waitMs += performance.now() - start; });
        };
        const windows = [0, 4, 8, 16];
        for (const windowMiB of reverse ? windows.reverse() : windows) {
            const cache = createWeightCache(device, { gpuLimit: 0, ramLimit: 3 * bytes },
                { signal, streamWindowBytes: windowMiB * MiB });
            const kernels = await createFlashKernels(device, signal, cache);
            for (const batch of [8, 1]) {
                const inputs = Array.from({ length: batch }, (_, j) =>
                    Float32Array.from({ length: embedding }, (_, i) => Math.sin(i * 0.27 + j)));
                counts = { windowMiB, batch, reads: 0, submits: 0, weightBuffers: 0, allocatedBytes: 0, waits: 0, waitMs: 0 };
                const before = cache.stats(), start = performance.now();
                const values = await kernels.gemmaFfn(gate, up, down, inputs);
                const elapsedMs = performance.now() - start, after = cache.stats();
                if (!references.has(batch)) references.set(batch, values);
                const expected = references.get(batch);
                if (values.some((row, i) => row.some((value, j) => value !== expected[i][j]))) {
                    throw new Error("Streaming changed the feed-forward result.");
                }
                const fileBytes = after.fileBytes - before.fileBytes, ramBytes = after.ramHits - before.ramHits;
                const streamedBytes = after.streamBytes - before.streamBytes;
                if (fileBytes !== (batch === 8 ? 3 * bytes : 0) || ramBytes !== (batch === 1 ? 3 * bytes : 0) ||
                    streamedBytes !== (windowMiB ? 3 * bytes : 0)) throw new Error("Unexpected weight traffic.");
                if (windowMiB) {
                    counts.waits = after.streamWaits - before.streamWaits;
                    counts.waitMs = after.streamWaitMs - before.streamWaitMs;
                }
                results.push({ ...counts, fileBytes, ramBytes, streamedBytes, elapsedMs });
            }
        }
        return results;
    } finally {
        device.destroy();
    }
}
