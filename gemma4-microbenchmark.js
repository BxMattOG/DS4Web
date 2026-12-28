import { flashRowBytes, Q4_0, Q8_0 } from "./flash-kernels.js";
import { benchmarkSchedule, benchmarkVariants } from "./gemma4-benchmark-report.js";
import { gemmaLayouts, gemmaShape } from "./gemma4-weights.js";
import { availableLocalRam, createWeightCache } from "./weight-cache.js";

// Generate the rows requested by the real weight cache. Seed by absolute
// row so overlapping reads, tile sizes and streaming modes agree bit for bit.
// Each 32-value block starts with a finite binary16 scale, as in the FFN trace.
export function packedRows({ columns, type, seed }, start, count) {
    const stride = flashRowBytes(type, columns), bytes = new Uint8Array(stride * count);
    const block = type === Q4_0 ? 18 : 34;
    for (let row = 0; row < count; row++) {
        let state = seed + Math.imul(start + row, 0x9e3779b1);
        for (let i = row * stride; i < (row + 1) * stride; i += block) {
            bytes[i + 1] = type === Q4_0 ? 0x1c : 0x0c;
            for (let j = 2; j < block; j++) {
                state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
                bytes[i + j] = state >>> 24;
            }
        }
    }
    return bytes;
}

export function projectionPlan({ operation, format, batch, location, experiment }) {
    if (!["Q4_0", "Q8_0"].includes(format) || !["gpu", "ram"].includes(location) ||
        !Number.isInteger(batch) || batch < 1 || batch > 96) throw new Error("Invalid projection settings.");
    if (!["default", "stream", "packed"].includes(experiment)) throw new Error("Choose a projection experiment.");
    if (location === "gpu" && experiment === "stream") throw new Error("Use RAM weights to compare streaming.");
    if (experiment === "packed" && batch < 8) throw new Error("Use at least eight input rows to compare packed kernels.");
    if (operation === "vocabulary" && batch !== 1) throw new Error("Vocabulary scoring uses one row.");
    const { layers, head } = gemmaLayouts(gemmaShape);
    const global = operation === "globalQkv" || operation === "globalOutput";
    const layer = layers[gemmaShape.sliding.indexOf(!global)];
    let ids;
    switch (operation) {
        case "ffn": ids = ["ffn_gate", "ffn_up", "ffn_down"]; break;
        case "gate": ids = ["ffn_gate"]; break;
        case "down": ids = ["ffn_down"]; break;
        case "slidingQkv": ids = ["attn_q", "attn_k", "attn_v"]; break;
        case "globalQkv": ids = ["attn_q", "attn_k"]; break; // K and V are shared.
        case "slidingOutput": case "globalOutput": ids = ["attn_output"]; break;
        case "vocabulary": ids = ["output"]; break;
        default: throw new Error("Unknown Gemma projection.");
    }
    const type = format === "Q4_0" ? Q4_0 : Q8_0;
    const matrices = ids.map((id, i) => {
        const { name, dims: [columns, rows] } = (id === "output" ? head : layer).find((def) => def.id === id);
        return { name, columns, rows, type, seed: [31, 71, 83][i], bytes: rows * flashRowBytes(type, columns) };
    });
    const weightBytes = matrices.reduce((sum, matrix) => sum + matrix.bytes, 0);
    const budget = location === "gpu" ? { gpuLimit: weightBytes, ramLimit: 0 } : { gpuLimit: 0, ramLimit: weightBytes };
    return { operation, format, batch, location, matrices, weightBytes, budget };
}

function outputError(reference, output) {
    if (output.length !== reference.length) throw new Error("Unexpected projection output shape.");
    let error = 0;
    for (let i = 0; i < output.length; i++) {
        if (reference[i].length !== output[i].length) throw new Error("Unexpected projection output width.");
        for (let j = 0; j < output[i].length; j++) {
            error = Math.max(error, Math.abs(reference[i][j] - output[i][j]));
        }
    }
    if (!Number.isFinite(error)) throw new Error("Nonfinite projection result.");
    return error;
}

export async function runGemmaMicrobenchmark(device, _files, options, signal, send, common, prepare) {
    const { experiment, repeats } = common;
    const plan = projectionPlan(options);
    const { matrices, operation, weightBytes, budget, batch, location } = plan;
    const { variants } = benchmarkVariants(experiment);
    const schedule = [...benchmarkSchedule(variants, repeats)];
    send({ progress: "Preparing full-size Gemma projections…" });
    const available = await availableLocalRam(signal);
    if (available !== null && available < weightBytes + 512 * 1024 ** 2) {
        throw new Error("Insufficient free RAM for this projection. Choose a smaller matrix.");
    }
    const cache = createWeightCache(device, budget, { signal });
    const { kernels, counters } = await prepare(cache);
    if (batch > (kernels.gemmaPrefillRows ?? 32)) throw new Error("Reduce the batch to 32 rows or fewer on this device.");
    const tensors = matrices.map((matrix) => ({
        ...matrix, async readRows(first, count) {
            signal.throwIfAborted();
            return packedRows(matrix, first, count);
        },
    }));
    const inputs = Array.from({ length: batch }, (_, j) =>
        Float32Array.from({ length: matrices[0].columns }, (_, i) => Math.sin(i * 0.27 + j)));
    send({ benchmarkHeader: { ...common, ...plan, schema: "ds4web-gemma-projection/1", paths: counters.paths,
        variants, skipped: [], total: schedule.length } });
    let reference;
    for (const [index, { stage, round, variant }] of schedule.entries()) {
        signal.throwIfAborted();
        send({ progress: `${index + 1}/${schedule.length} · ${variant.label} · ${stage} ${round || ""}` });
        counters.variant = variant;
        await counters.profiler?.start();
        const phases = {};
        counters.phase(phases, "projection");
        const start = performance.now();
        const output = operation === "ffn" ? await kernels.gemmaFfn(...tensors, inputs) :
            tensors.length > 1 ? await kernels.gemmaQkv(tensors, inputs) : await kernels.gemmaMatvec(tensors[0], inputs);
        const elapsedMs = performance.now() - start;
        counters.phase(phases);
        const profileError = await counters.profiler?.finish(phases);
        signal.throwIfAborted();
        const stats = phases.projection;
        // A failed allocation can silently switch real inference to another
        // weight source. Never attribute regeneration time to a warm cache.
        if (stage !== "cold" && (stats.fileBytes || (location === "gpu" ? stats.gpuHits : stats.ramHits) !== weightBytes)) {
            throw new Error("The requested weight cache did not stay warm. Try RAM or a smaller projection.");
        }
        const rows = operation !== "ffn" && tensors.length > 1 ? output.flat() : output;
        if (stage === "warmup" && variant.id === "default") reference = rows;
        const maxAbsDiff = reference ? outputError(reference, rows) : null;
        send({ benchmarkTrial: { stage, round, variant: variant.id, elapsedMs, maxAbsDiff, phases, profileError,
            streamReduced: cache.stats().streamReduced, rowsPerSecond: elapsedMs > 0 ? batch * 1000 / elapsedMs : null } });
    }
}
