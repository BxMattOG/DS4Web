// Shared by the worker, the diagnostics view and model-free tests.
import { decodeTileReference, decodeTileRows, decodeTileThresholds, defaultDecodeTileThreshold } from "./gemma4-decode-tiles.js";

const MiB = 1024 ** 2;

export function supportsFfnPairTest(operation, format, batch) {
    return ["gate", "down", "ffn"].includes(operation) && format === "Q4_0" &&
        batch >= 8 && (batch % 8 === 0 || batch > 32);
}

export function benchmarkVariants(experiment, rowLimit, paths = {}, wideRows = []) {
    const { packedFfn, tiledPrefill, decodeTileThreshold = defaultDecodeTileThreshold() } = paths;
    const variants = [{ id: "default", label: "Default" }], skipped = [];
    const include = (name) => experiment === name || experiment === "all";
    if (include("stream")) {
        // The default stream is 16 MiB. Keep GPU and RAM residency fixed.
        for (const size of [0, 4, 8]) variants.push({
            id: "stream-" + size, label: size ? `Stream ${size} MiB` : "Stream off", streamWindowBytes: size * MiB,
        });
    }
    if (include("queue")) {
        if (experiment === "queue") variants[0].label = "Default (2)";
        for (const streamDepth of [4, 6]) variants.push({
            id: "queue-" + streamDepth, label: "Depth " + streamDepth, streamDepth,
        });
    }
    if (include("batch")) {
        for (const rows of [32, 48, 64, 96]) {
            if (rows > rowLimit) skipped.push(`${rows} rows exceed the device limit.`);
            else if (rows !== rowLimit) variants.push({ id: "batch-" + rows, label: rows + " rows", rows });
        }
    }
    if (include("wide")) {
        if (wideRows.length) {
            variants.push({ id: "wide-auto", label: "Adaptive", widePrefill: true });
            for (const rows of wideRows) variants.push({ id: "batch-" + rows, label: rows + " rows", rows });
        } else skipped.push("Wide prefill exceeds the device limit.");
    }
    if (include("four-query")) variants.push({ id: "four-query", label: "Four queries", fourQuery: true });
    if (experiment === "prefill-pairs") {
        // Repeat the exact automatic path under a second label to expose timing variation.
        variants.push({ id: "repeat", label: "Default repeat" });
        if (tiledPrefill || packedFfn) variants.push({ id: "ffn-single", label: "Portable FFN ×8", ffnRows: 1 });
        variants.push({ id: "prefill-pairs", label: "Two FFN rows", ffnRows: 2 });
    }
    if (include("prefill-tail")) {
        if (tiledPrefill) variants.push({ id: "prefill-tail", label: "Compact final tile", compactTail: true });
        else skipped.push("Partial prefill tiles require the tiled projection path on this device.");
    }
    if (include("decode-tiles")) {
        variants[0] = { id: "default", label: "Default (" + decodeTileThreshold + ")", decodeTileThreshold };
        for (const threshold of decodeTileThresholds) {
            if (threshold === decodeTileThreshold) continue;
            variants.push({ id: "decode-" + threshold, label: "Tile at " + threshold, decodeTileThreshold: threshold });
        }
    }
    // Keep specialized FFN decode sweeps opt-in. Paired scales also reserve a second layout.
    if (experiment === "fixed-q4") variants.push({ id: "fixed-q4", label: "Fixed Q4", fixedQ4: true });
    if (experiment === "paired-scales") variants.push({ id: "paired-scales", label: "Paired scales", pairedScales: true });
    if (include("partial")) variants.push({ id: "partial-off", label: "Partial off", partial: false });
    if (include("fusion")) variants.push({ id: "fusion-on", label: "Paged fusion", pagedFusion: true });
    if (include("packed")) {
        for (const packedRows of [4, 8]) variants.push({
            id: "packed-" + packedRows, label: "Portable ×" + packedRows, packedRows,
        });
    }
    if (include("kv")) variants.push({ id: "kv-off", label: "KV reuse off", retainKv: false });
    if (include("intel")) {
        if (packedFfn) variants.push({ id: "intel-off", label: "Intel FFN off", intelFfn: false });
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

function queueNotes(variant, trials, baseline) {
    if (!variant.streamDepth) return [];
    const active = (group, key) => group.some((t) => Object.values(t.phases).some((p) => p[key] > 0));
    if (!active(baseline, "streamBytes")) return ["No baseline streaming"];
    if (!active(trials, "streamBytes")) return ["No streaming"];
    if (!active(baseline, "streamFences")) return ["No baseline fences"];
    if (!active(baseline, "streamWaits")) return ["No baseline waits"];
    return [];
}

// Compare actual activity. A requested optimization can be bypassed by device
// limits, short suffixes, complete weight residency or an allocation fallback.
function caveats(variant, trials, baseline) {
    const notes = queueNotes(variant, trials, baseline);
    const anyStream = (trial) => Object.values(trial.phases).some((p) => p.streamBytes > 0);
    if (variant.streamWindowBytes !== undefined && !baseline.some(anyStream)) notes.push("No baseline streaming");
    if (variant.streamWindowBytes > 0 && !trials.some(anyStream)) notes.push("No streaming");
    if (variant.streamWindowBytes > 0 && trials.some(anyStream) && trials.every((t) => baseline.some((b) =>
        Object.keys(t.phases).every((key) => t.phases[key].streamWindows === b.phases[key].streamWindows)))) {
        notes.push("Same stream window count");
    }
    if ((variant.rows || variant.widePrefill) && trials.every((t) => baseline.some((b) => b.batches.join() === t.batches.join()))) {
        notes.push("Same batches");
    }
    if (variant.fourQuery && !trials.some((t) => t.result.fourQueryBatches)) notes.push("Four-query attention inactive");
    if (variant.decodeTileThreshold && variant.decodeTileThreshold < decodeTileReference) {
        const active = trials.filter((t) => t.result.earlyTileSteps > 0).length;
        if (!active) notes.push("No earlier tiled steps");
        else if (active < trials.length) notes.push("Earlier tiling inactive in some runs");
    }
    if (variant.partial === false && !baseline.some((t) => t.result.partialSteps)) notes.push("No partial decode");
    if (variant.retainKv === false && !baseline.some((t) => t.result.prefillKv?.reusedBytes || t.result.decodeKv?.reusedBytes)) {
        notes.push("No baseline KV reuse");
    }
    if (variant.pagedFusion && !trials.some((t) => t.phases.prefill.projections.pagedFfn || t.phases.decode?.projections?.pagedFfn)) {
        notes.push("No paged layers fused");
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

function gpuMetrics(samples, steps = 1) {
    const keys = new Set(samples.flatMap((p) => Object.keys(p.groups)));
    const groups = Object.fromEntries([...keys].map((key) =>
        [key, stats(samples.map((p) => p.groups[key]?.ms / steps))]));
    return { groups, passMs: stats(samples.map((p) => p.passMs / steps)) };
}

// Average each operation's GPU time over the positions within one run before
// taking medians. Keep only ranges with identical coverage in all complete runs.
function gpuWindows(complete) {
    const windows = [];
    for (const [i, { first, last }] of (complete[0]?.windows ?? []).entries()) {
        const samples = complete.map((p) => p.windows?.[i]);
        if (samples.every((w) => w?.first === first && w.last === last)) {
            windows.push({ first, last, ...gpuMetrics(samples, last - first + 1) });
        }
    }
    return windows;
}

function profileSummary(group, notes) {
    if (group.some((t) => t.profileError)) notes.push("GPU timing unavailable");
    if (!Object.values(group[0].phases).some((p) => p.host)) return;
    const profile = {};
    let incomplete = false, rounded = false;
    for (const name of Object.keys(group[0].phases)) {
        const phases = group.map((t) => t.phases[name]).filter(Boolean);
        const host = Object.fromEntries(["firstSubmitMs", "writeMs", "mappedUploadMs", "submitMs", "mapWaitMs", "drainWaitMs"].map((key) =>
            [key, stats(phases.map((p) => p.host[key]))]));
        const stamps = phases.map((p) => p.gpu).filter(Boolean);
        const complete = stamps.filter((p) => !p.invalid && !p.skipped);
        if (stamps.length !== complete.length) incomplete = true;
        if (stamps.some((p) => p.zero)) rounded = true;
        profile[name] = { host, ...gpuMetrics(complete), gapMs: stats(complete.map((p) => p.gapMs)),
            streamWaitMs: stats(phases.map((p) => p.streamWaitMs)) };
        if (name === "decode" && stamps.length) {
            profile.decode.coverage = {
                valid: stamps.reduce((n, p) => n + p.passes, 0),
                total: stamps.reduce((n, p) => n + p.passes + p.invalid + p.skipped, 0),
                completeRuns: complete.length, runs: phases.length,
            };
            profile.decode.windows = gpuWindows(complete);
        }
    }
    if (incomplete) notes.push("Incomplete GPU samples excluded");
    if (rounded) notes.push("Some GPU timestamps rounded to zero");
    return profile;
}

function relativeMetrics(samples, defaults) {
    const metrics = {};
    for (const key of Object.keys(samples[0])) {
        const metric = stats(samples.map((s) => s[key]));
        const reference = defaults?.[key]?.median;
        if (metric && reference) metric.changePct = (metric.median / reference - 1) * 100;
        metrics[key] = metric;
    }
    return metrics;
}

// A batch cap or a reused prefix can leave the final tile completely full.
// Count actual weight-tile dispatches, including those in fused layers.
function reportTail(group, phase, metrics, notes) {
    const counts = group.map((t) => t.phases[phase].projections.tiledTail ?? 0);
    metrics.tailDispatches = stats(counts);
    if (!metrics.tailDispatches.max) notes.push("No compact final tile");
    else if (!metrics.tailDispatches.min) notes.push("Compact final tile inactive in some runs");
}

function reportFfnRows(variant, group, baseline, phase, metrics, notes) {
    const key = variant.ffnRows === 2 ? "ffnPairs" : "ffnSingle";
    const counts = group.map((t) => t.phases[phase].projections[key] ?? 0);
    metrics.ffnRowDispatches = stats(counts);
    if (!metrics.ffnRowDispatches.max) notes.push("No eligible Q4_0 FFN batches");
    else if (!metrics.ffnRowDispatches.min) notes.push("FFN test inactive in some runs");
    if (phase === "prefill" && baseline.length &&
        [...group, ...baseline].some((t) => t.batches.join() !== baseline[0].batches.join())) notes.push("Different prefill batches");
    if (metrics.ffnRowDispatches.min && group.every((t) => t.portableComparison)) {
        const comparisons = group.map((t) => t.portableComparison);
        metrics.portableDiff = stats(comparisons.map((c) => c.maxAbsDiff ?? c.maxAbsLogitDiff));
        if (comparisons.some((c) => c.idsMatch === false)) notes.push("Portable token mismatch");
    }
}

function projectionSummary({ variants, trials }) {
    const rows = [];
    const measured = trials.filter((t) => t.stage === "measured");
    const baseline = measured.filter((t) => t.variant === "default");
    let defaults;
    for (const variant of variants) {
        const group = measured.filter((t) => t.variant === variant.id);
        if (!group.length) continue;
        const notes = queueNotes(variant, group, baseline);
        const metrics = relativeMetrics(group.map(({ elapsedMs, rowsPerSecond, phases: { projection: p } }) => ({
            elapsedMs, rowsPerSecond, submissions: p.submissions, streamWindows: p.streamWindows,
            streamWaitMs: p.streamWaitMs, uploadBytes: p.uploadBytes, readbacks: p.readbacks,
            streamFences: p.streamFences, streamWaits: p.streamWaits, peakBufferBytes: p.peakBufferBytes,
        })), defaults);
        if (variant.id === "default") defaults = metrics;
        if (variant.streamWindowBytes !== undefined && !baseline.some((t) => t.phases.projection.streamBytes)) {
            notes.push("No baseline streaming");
        } else if (variant.streamWindowBytes > 0 && metrics.streamWindows.median === defaults.streamWindows.median) {
            notes.push("Same stream window count");
        }
        if (group.some((t) => t.streamReduced)) notes.push("Streaming fallback");
        if (variant.ffnRows) reportFfnRows(variant, group, baseline, "projection", metrics, notes);
        if (variant.compactTail) reportTail(group, "projection", metrics, notes);
        if (variant.packedRows) {
            const kernel = "packed" + variant.packedRows;
            if (!group.some((t) => t.phases.projection.projections[kernel])) notes.push("Requested kernel inactive");
            else if (baseline.every((t) => {
                const used = t.phases.projection.projections;
                return used[kernel] && Object.keys(used).length === 1;
            })) notes.push("Same packed kernel");
        }
        rows.push({ variant: variant.id, label: variant.label, runs: group.length, metrics, notes,
            maxAbsDiff: Math.max(...group.map((t) => t.maxAbsDiff)), profile: profileSummary(group, notes) });
    }
    return rows;
}

// The first output comes from prefill. The first resident submission includes
// setup. Skip both, and time a greedy pair as a unit (one GPU readback).
export function decodeWindows({ tokenMs, result, decodeMode, comparison }) {
    if (!["full", "partial"].includes(decodeMode) || !comparison?.idsMatch) return {};
    const size = result.residentPairs ? 2 : 1;
    const end = size === 2 ? Math.min(tokenMs.length - 1, 2 * result.residentPairs) : tokenMs.length - 1;
    const windows = {};
    for (let i = size; i + size <= end; i += size) {
        const pos = result.promptTokens + i;
        const band = Math.floor(pos / decodeTileRows) * decodeTileRows;
        // Never split the time of a pair between two position ranges.
        if (pos + size > band + decodeTileRows || band < decodeTileRows || band > decodeTileReference) continue;
        const sample = windows[band] ??= { first: pos, size, intervals: [] };
        sample.last = pos + size - 1;
        sample.intervals.push((tokenMs[i + size] - tokenMs[i]) / size);
    }
    return windows;
}

function windowSummary(group, baseline) {
    if (!baseline.length || [...group, ...baseline].some((t) => t.decodeMode !== baseline[0].decodeMode ||
        t.residentLayers !== baseline[0].residentLayers || t.result.residentKernel !== baseline[0].result.residentKernel)) return {};
    const trials = group.map(decodeWindows);
    const defaults = baseline.map(decodeWindows);
    const windows = {};
    for (const band of decodeTileThresholds) {
        const reference = defaults[0]?.[band];
        if (!reference) continue;
        const { first, last, size } = reference;
        // A shorter generation, different pairing or fallback must not silently
        // change the positions contributing to one side of the comparison.
        if (![...trials, ...defaults].every((t) => t[band]?.first === first &&
            t[band].last === last && t[band].size === size)) continue;
        const median = (t) => stats(t[band].intervals).median;
        const ms = stats(trials.map(median));
        const base = stats(defaults.map(median)).median;
        if (group[0].variant !== "default" && base > 0) ms.changePct = (ms.median / base - 1) * 100;
        windows[band] = { first, last, size, ms };
    }
    return windows;
}

export function benchmarkSummary(report) {
    if (report.source === "micro") return projectionSummary(report);
    const { variants, turns, trials } = report;
    const rows = [];
    for (const { turn } of turns) {
        const measured = trials.filter((t) => t.stage === "measured" && t.turn === turn);
        const baseline = measured.filter((t) => t.variant === "default");
        const thresholds = variants.some((v) => v.decodeTileThreshold);
        let defaults;
        for (const variant of variants) {
            const group = measured.filter((t) => t.variant === variant.id);
            if (!group.length) continue;
            const metrics = relativeMetrics(group.map((t) => {
                if (report.experiment === "paired-scales" || report.experiment === "fixed-q4") {
                    const peakBufferBytes = Math.max(...Object.values(t.phases).map((p) => p.peakBufferBytes));
                    return { ...t.rates, elapsedMs: t.elapsedMs, peakBufferBytes };
                }
                if (report.experiment === "queue") {
                    const phases = Object.values(t.phases);
                    const total = (key) => phases.reduce((sum, p) => sum + p[key], 0);
                    return { ...t.rates, streamFences: total("streamFences"), streamWaits: total("streamWaits"),
                        streamWaitMs: total("streamWaitMs"), peakBufferBytes: Math.max(...phases.map((p) => p.peakBufferBytes)) };
                }
                const { peakBufferBytes } = t.phases.prefill;
                return peakBufferBytes === undefined ? t.rates : { ...t.rates, peakBufferBytes };
            }), defaults);
            if (variant.decodeTileThreshold) metrics.earlyTileSteps = stats(group.map((t) => t.result.earlyTileSteps));
            if (variant.id === "default") defaults = metrics;
            const notes = caveats(variant, group, baseline);
            if (variant.pairedScales || variant.fixedQ4) {
                const key = variant.fixedQ4 ? "fixedQ4Down" : "pairedDown";
                const counts = group.map((t) => t.phases.decode?.projections[key] ?? 0);
                metrics[variant.fixedQ4 ? "fixedQ4Dispatches" : "pairedDispatches"] = stats(counts);
                if (counts.includes(0)) notes.push(variant.fixedQ4 ? "Fixed Q4 inactive" : "Paired FFN inactive");
            }
            if (variant.ffnRows) reportFfnRows(variant, group, baseline, "prefill", metrics, notes);
            if (variant.compactTail) reportTail(group, "prefill", metrics, notes);
            const windows = thresholds && (variant.id === "default" || variant.decodeTileThreshold)
                ? windowSummary(group, baseline) : undefined;
            rows.push({ turn, windows, variant: variant.id, label: variant.label, runs: group.length, metrics,
                maxAbsLogitDiff: Math.max(...group.map((t) => t.comparison.maxAbsLogitDiff)),
                maxAbsHiddenDiff: Math.max(...group.map((t) => t.comparison.maxAbsHiddenDiff)),
                idsMatch: group.every((t) => t.comparison.idsMatch), notes, profile: profileSummary(group, notes) });
        }
    }
    return rows;
}
