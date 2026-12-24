// Shared by the worker, the diagnostics view and model-free tests.
const MiB = 1024 ** 2;

export function benchmarkVariants(experiment, rowLimit, intelFfn) {
    const variants = [{ id: "default", label: "Default" }], skipped = [];
    const include = (name) => experiment === name || experiment === "all";
    if (include("stream")) {
        // The default stream is 16 MiB. Keep GPU and RAM residency fixed.
        for (const size of [0, 4, 8]) variants.push({
            id: "stream-" + size, label: size ? `Stream ${size} MiB` : "Stream off", streamWindowBytes: size * MiB,
        });
    }
    if (include("batch")) {
        for (const rows of [32, 48, 64, 96]) {
            if (rows > rowLimit) skipped.push(`${rows} rows exceed the device limit.`);
            else if (rows !== rowLimit) variants.push({ id: "batch-" + rows, label: rows + " rows", rows });
        }
    }
    if (include("partial")) variants.push({ id: "partial-off", label: "Partial off", partial: false });
    if (include("packed")) {
        for (const packedRows of [4, 8]) variants.push({
            id: "packed-" + packedRows, label: "Portable ×" + packedRows, packedRows,
        });
    }
    if (include("kv")) variants.push({ id: "kv-off", label: "KV reuse off", retainKv: false });
    if (include("intel")) {
        if (intelFfn) variants.push({ id: "intel-off", label: "Intel FFN off", intelFfn: false });
        else skipped.push("The Intel FFN comparison requires the Xe-LPG portable path.");
    }
    if (variants.length === 1 && experiment !== "default") {
        throw new Error(skipped.join(" ") || "Unknown benchmark experiment.");
    }
    return { variants, skipped };
}

export function* benchmarkSchedule(variants, repeats) {
    if (!Number.isSafeInteger(repeats) || repeats < 1 || repeats > 20) throw new Error("Choose 1 to 20 measured runs.");
    // The first default pass can load weights without compiling resident pipelines.
    yield { variant: variants[0], stage: "cold", round: 0 };
    for (const variant of variants) yield { variant, stage: "warmup", round: 0 };
    for (let round = 1; round <= repeats; round++) {
        const offset = Math.floor((round - 1) / 2) % variants.length;
        const order = variants.slice(offset).concat(variants.slice(0, offset));
        for (const variant of round % 2 ? order : order.reverse()) yield { variant, stage: "measured", round };
    }
}

export function benchmarkComparison(reference, current) {
    const { ids, logits, hidden } = current;
    function maxError(a, b) {
        if (a.length !== b.length) throw new Error("Inconsistent Gemma output dimensions.");
        let error = 0;
        for (let i = 0; i < a.length; i++) {
            // Suppressed output tokens have negative-infinite scores in both runs.
            if (a[i] === -Infinity && b[i] === -Infinity) continue;
            const delta = Math.abs(a[i] - b[i]);
            if (!Number.isFinite(delta)) throw new Error("Invalid Gemma benchmark output.");
            error = Math.max(error, delta);
        }
        return error;
    }
    const mismatch = ids.findIndex((id, i) => id !== reference.ids[i]);
    return {
        idsMatch: mismatch < 0 && ids.length === reference.ids.length,
        firstMismatch: mismatch >= 0 ? mismatch : ids.length === reference.ids.length ? null : ids.length,
        maxAbsLogitDiff: maxError(reference.logits, logits),
        maxAbsHiddenDiff: maxError(reference.hidden, hidden),
    };
}

export function benchmarkDecode(result, layers) {
    // When EOS ends a reply, the last evaluated step scores the stop token.
    const expected = Math.max(0, result.generated - (result.reason === "eos" ? 0 : 1));
    const steps = (result.residentSteps ?? 0) + (result.partialSteps ?? 0);
    const residentLayers = result.residentSteps ? layers : result.partialLayers ?? 0;
    let decodeMode = expected ? "paged" : "none";
    if (steps) decodeMode = steps < expected ? "mixed" : result.partialSteps ? "partial" : "full";
    return { residentLayers, decodeMode };
}

export function benchmarkRates({ fresh, prefillMs, headMs, tokenMs }) {
    const count = tokenMs.length;
    const rate = (n, ms) => n > 0 && ms > 0 ? 1000 * n / ms : null;
    return {
        prefillMs, headMs, prefillTps: rate(fresh, prefillMs), firstMs: tokenMs[0] ?? null,
        secondGapMs: count >= 2 ? tokenMs[1] - tokenMs[0] : null,
        decodeTps: rate(count - 1, tokenMs.at(-1) - tokenMs[0]),
        steadyTps: rate(count - 2, tokenMs.at(-1) - tokenMs[1]),
    };
}

function stats(values) {
    const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
    const n = sorted.length;
    if (!n) return null;
    return { n, min: sorted[0], median: (sorted[(n - 1) >> 1] + sorted[n >> 1]) / 2, max: sorted[n - 1] };
}

// Compare actual activity. A requested optimization can be bypassed by device
// limits, short suffixes, complete weight residency or an allocation fallback.
function caveats(variant, trials, baseline) {
    const notes = [];
    const anyStream = (trial) => Object.values(trial.phases).some((p) => p.streamBytes > 0);
    if (variant.streamWindowBytes !== undefined && !baseline.some(anyStream)) notes.push("No baseline streaming");
    if (variant.streamWindowBytes > 0 && !trials.some(anyStream)) notes.push("No streaming");
    if (variant.streamWindowBytes > 0 && trials.some(anyStream) && trials.every((t) => baseline.some((b) =>
        Object.keys(t.phases).every((key) => t.phases[key].streamWindows === b.phases[key].streamWindows)))) {
        notes.push("Same stream window count");
    }
    if (variant.rows && trials.every((t) => baseline.some((b) => b.batches.join() === t.batches.join()))) {
        notes.push("Same batches");
    }
    if (variant.partial === false && !baseline.some((t) => t.result.partialSteps)) notes.push("No partial decode");
    if (variant.retainKv === false && !baseline.some((t) => t.result.prefillKv?.reusedBytes || t.result.decodeKv?.reusedBytes)) {
        notes.push("No baseline KV reuse");
    }
    if (variant.intelFfn === false && !baseline.some((t) => t.phases.prefill.projections.intelGateUp)) notes.push("Intel FFN inactive");
    if (variant.packedRows && !trials.some((t) => t.phases.prefill.projections["packed" + variant.packedRows])) {
        notes.push("Requested kernel inactive");
    }
    if (variant.packedRows && baseline.length && baseline.every((t) => {
        const { packed4 = 0, packed8 = 0, tiled = 0 } = t.phases.prefill.projections;
        return !tiled && (variant.packedRows === 4 ? packed4 && !packed8 : packed8 && !packed4);
    })) notes.push("Same packed kernel");
    if (trials.some((t) => t.cache.gpuReduced || t.cache.ramReduced || t.cache.streamReduced || t.cache.monitorUnavailable)) {
        notes.push("Memory fallback");
    }
    if (trials.some((t) => t.optimizations.some((s) => s.startsWith("Low WebGPU memory")))) notes.push("Batch retry");
    if (trials.some((t) => Object.values(t.phases).some((p) => p.fileBytes))) notes.push("File reads");
    if (trials.some((t) => !t.comparison.idsMatch)) notes.push("Token mismatch");
    if (trials.some((t) => t.result.generated < 3)) notes.push("Too few tokens for steady decode");
    if (trials.some((t) => t.fresh !== baseline[0]?.fresh)) notes.push("Different prefix reuse");
    return notes;
}

export function benchmarkSummary({ variants, turns, trials }) {
    const rows = [];
    for (const { turn } of turns) {
        const measured = trials.filter((t) => t.stage === "measured" && t.turn === turn);
        const baseline = measured.filter((t) => t.variant === "default");
        let defaults;
        for (const variant of variants) {
            const group = measured.filter((t) => t.variant === variant.id);
            if (!group.length) continue;
            const metrics = Object.fromEntries(Object.keys(group[0].rates).map((name) =>
                [name, stats(group.map((t) => t.rates[name]))]));
            if (variant.id === "default") defaults = metrics;
            else for (const [key, metric] of Object.entries(metrics)) {
                const reference = defaults?.[key]?.median;
                if (metric && reference) metric.changePct = (metric.median / reference - 1) * 100;
            }
            rows.push({ turn, variant: variant.id, label: variant.label, runs: group.length, metrics,
                maxAbsLogitDiff: Math.max(...group.map((t) => t.comparison.maxAbsLogitDiff)),
                maxAbsHiddenDiff: Math.max(...group.map((t) => t.comparison.maxAbsHiddenDiff)),
                idsMatch: group.every((t) => t.comparison.idsMatch), notes: caveats(variant, group, baseline) });
        }
    }
    return rows;
}
