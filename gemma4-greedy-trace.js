// DevTools diagnostic. Compare a complete vocabulary projection through
// token selection. The baseline can come from a second checkout.
import { sampleFlashToken } from "./flash-engine.js";
import { createFlashKernels, flashRowBytes, Q4_0, Q8_0 } from "./flash-kernels.js";
import { filterGemmaLogits, gemmaGreedyCandidate, gemmaGreedyToken } from "./gemma4-layer.js";
import { gemmaShaders } from "./gemma4-setup.js";
import { packedRows } from "./gemma4-microbenchmark.js";
import { gemmaShape } from "./gemma4-weights.js";
import { createWeightCache } from "./weight-cache.js";

export async function traceGemmaGreedy({ runs = 6, columns = 32, q8 = false, streamed = false,
    control = createFlashKernels } = {}) {
    if (!Number.isSafeInteger(runs) || runs < 1 || !Number.isInteger(columns) ||
        columns < 32 || columns > gemmaShape.embedding || columns % 32) throw new Error("Invalid head trace settings.");
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error("A WebGPU adapter is required.");
    const device = await adapter.requestDevice();
    const { vendor, architecture, isFallbackAdapter } = adapter.info;
    const signal = new AbortController().signal;
    const { vocab, softcap } = gemmaShape;
    const model = { shape: { vocab, softcap }, suppressed: [0, 31, 32, 127, vocab - 1] };
    const type = q8 ? Q8_0 : Q4_0, bytes = flashRowBytes(type, columns) * vocab;
    const tensor = { name: "output.weight", columns, rows: vocab, seed: 31, type,
        readRows: async (start, count) => packedRows(tensor, start, count) };
    try {
        const cache = createWeightCache(device, { gpuLimit: streamed ? 0 : bytes + 4096,
            ramLimit: streamed ? bytes + 4096 : 0 }, { signal });
        const base = await control(device, signal, cache), candidate = await createFlashKernels(device, signal, cache);
        // Measure the tail separately because the projection dominates on software adapters.
        const allocate = device.createBuffer.bind(device);
        let mappedAt, readBytes;
        device.createBuffer = (options) => {
            const buffer = allocate(options);
            if (options.usage & GPUBufferUsage.MAP_READ) {
                const range = buffer.getMappedRange.bind(buffer);
                buffer.getMappedRange = (...args) => {
                    mappedAt = performance.now();
                    readBytes += buffer.size;
                    return range(...args);
                };
            }
            return buffer;
        };
        const trials = [];
        for (let round = 0; round <= runs; round++) {
            const row = Float32Array.from({ length: columns }, (_, i) => Math.sin(i * 0.27 + round));
            const ids = [];
            for (const version of round % 2 ? ["cpu", "base"] : ["base", "cpu"]) {
                mappedAt = undefined;
                readBytes = 0;
                const before = cache.stats(), start = performance.now();
                const id = version === "base"
                    ? sampleFlashToken(filterGemmaLogits((await base.gemmaMatvec(tensor, [row]))[0], model), 0)
                    : await candidate.gemmaGreedyHead(tensor, row, model);
                const end = performance.now(), after = cache.stats();
                if (readBytes !== vocab * 4) throw new Error("Expected one vocabulary readback.");
                const gpu = after.gpuHits - before.gpuHits, ram = after.ramHits - before.ramHits;
                const file = after.fileBytes - before.fileBytes, stream = after.streamBytes - before.streamBytes;
                if (round && (file || (streamed ? ram : gpu) !== bytes || stream !== (streamed ? bytes : 0))) {
                    throw new Error("Unexpected weight source for a warm vocabulary projection.");
                }
                ids.push(id);
                trials.push({ round, version, ms: end - start, tailMs: end - mappedAt, id, gpu, ram, file, stream, readBytes });
            }
            if (ids[0] !== ids[1]) throw new Error("Gemma greedy output changed on round " + round);
        }
        return { vendor, architecture, isFallbackAdapter, vocab, columns, bytes, streamed, q8, trials };
    } finally { device.destroy(); }
}

// Start from identical scores already on device. Include the copy, map and
// selection so a smaller readback doesn't automatically count as a speedup.
export async function traceGemmaSelection({ runs = 24 } = {}) {
    if (!Number.isSafeInteger(runs) || runs < 1) throw new Error("Choose a positive run count.");
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error("A WebGPU adapter is required.");
    const device = await adapter.requestDevice();
    const { vendor, architecture, isFallbackAdapter } = adapter.info;
    const { vocab, softcap } = gemmaShape;
    const model = { shape: gemmaShape, suppressed: [2, 31, 32, 129, vocab - 1] };
    const { STORAGE, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage;
    const groups = Math.ceil(vocab / 1024);
    const trials = [];
    try {
        const source = device.createBuffer({ size: vocab * 4, usage: STORAGE | COPY_SRC | COPY_DST });
        const mask = new Uint32Array(Math.ceil(vocab / 32));
        for (const id of model.suppressed) mask[id >>> 5] |= 1 << (id & 31);
        const suppressed = device.createBuffer({ size: mask.byteLength, usage: STORAGE | COPY_DST });
        device.queue.writeBuffer(suppressed, 0, mask);
        const { pipeline } = gemmaShaders(device);
        async function select(version) {
            const gpu = version === "gpu";
            const encoder = device.createCommandEncoder();
            let candidates;
            if (gpu) {
                const pick = await pipeline("resident", "gemma_greedy_candidates");
                candidates = device.createBuffer({ size: groups * 16, usage: STORAGE | COPY_SRC });
                const pass = encoder.beginComputePass();
                pass.setPipeline(pick);
                pass.setBindGroup(0, device.createBindGroup({ layout: pick.getBindGroupLayout(0), entries: [
                    { binding: 0, resource: { buffer: source } },
                    { binding: 15, resource: { buffer: suppressed } },
                    { binding: 16, resource: { buffer: candidates } },
                ] }));
                pass.dispatchWorkgroups(groups);
                pass.end();
            }
            const scores = candidates ?? source;
            const readback = device.createBuffer({ size: scores.size, usage: MAP_READ | COPY_DST });
            encoder.copyBufferToBuffer(scores, 0, readback, 0, scores.size);
            device.queue.submit([encoder.finish()]);
            await readback.mapAsync(GPUMapMode.READ);
            let row;
            try {
                const mapped = new Float32Array(readback.getMappedRange());
                if (gpu) return gemmaGreedyCandidate(mapped, softcap);
                if (version === "cpu") return gemmaGreedyToken(mapped, model);
                row = mapped.slice();
            } finally {
                readback.unmap();
                readback.destroy();
                candidates?.destroy();
            }
            if (row.some((value) => !Number.isFinite(value))) throw new Error("Nonfinite projection result.");
            return sampleFlashToken(filterGemmaLogits(row, model), 0);
        }
        const versions = ["base", "cpu", "gpu"];
        for (let round = 0; round <= runs; round++) {
            const raw = Float32Array.from({ length: vocab }, (_, j) =>
                30 * Math.sin(j * 3.2 + round) * Math.sin(j * 0.9 - round));
            raw[31] = 100;
            raw[200 + (round * 17831) % (vocab - 300)] = 32;
            device.queue.writeBuffer(source, 0, raw);
            await device.queue.onSubmittedWorkDone();
            const expected = sampleFlashToken(filterGemmaLogits(raw, model), 0);
            const shift = round % 3, order = versions.slice(shift).concat(versions.slice(0, shift));
            if (round % 2) order.reverse();
            for (const version of order) {
                const start = performance.now();
                const id = await select(version);
                const ms = performance.now() - start;
                if (id !== expected) throw new Error("Unexpected greedy selection on round " + round);
                trials.push({ round, version, id, expected, ms, readBytes: version === "gpu" ? groups * 16 : source.size });
            }
        }
        return { vendor, architecture, isFallbackAdapter, vocab, trials };
    } finally { device.destroy(); }
}
