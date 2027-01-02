import assert from "node:assert/strict";
import { test } from "node:test";
import { benchmarkCounters, benchmarkPrompts, checkFixedQ4Trial, runGemmaBenchmark } from "./gemma4-benchmark.js";
import {
    benchmarkComparison, benchmarkDecode, benchmarkRates, benchmarkSchedule, benchmarkSummary, benchmarkVariants, decodeWindows,
} from "./gemma4-benchmark-report.js";

test("the sweep changes one option at a time and skips unsupported comparisons", () => {
    const { variants, skipped } = benchmarkVariants("all", 96, { packedFfn: true, tiledPrefill: true }, [128, 160, 192]);
    assert.deepEqual(skipped, []);
    assert.deepEqual(variants.map((v) => v.id), ["default", "stream-0", "stream-4", "stream-8", "queue-4", "queue-6", "batch-32",
        "batch-48", "batch-64", "wide-auto", "batch-128", "batch-160", "batch-192",
        "four-query", "prefill-tail", "decode-64", "decode-96", "decode-128", "partial-off", "fusion-on", "packed-4", "packed-8", "kv-off", "intel-off"]);
    assert.deepEqual(variants[0], { id: "default", label: "Default (32)", decodeTileThreshold: 32 });
    for (const variant of variants.slice(1)) assert.equal(Object.keys(variant).length, 3);
    const limited = benchmarkVariants("all", 32);
    assert.equal(limited.skipped.length, 6);
    assert.ok(limited.variants.every((v) => !v.rows && !v.compactTail && v.intelFfn === undefined));
    assert.throws(() => benchmarkVariants("intel", 96), /Xe-LPG/);
    assert.throws(() => benchmarkVariants("prefill-tail", 96), /tiled projection/);
    assert.throws(() => benchmarkVariants("batch", 32), /device limit/);
});

test("compact tiles report actual prefill or projection dispatches, including inactive controls", () => {
    const { variants } = benchmarkVariants("prefill-tail", 96, { tiledPrefill: true });
    assert.deepEqual(variants.map((v) => v.compactTail), [undefined, true]);
    for (const source of ["model", "micro"]) {
        const phase = source === "micro" ? "projection" : "prefill";
        const trials = variants.map(({ id }) => ({
            variant: id, turn: "opening", stage: "measured", rates: { prefillTps: 5 }, elapsedMs: 8, maxAbsDiff: 0,
            comparison: { idsMatch: true, maxAbsLogitDiff: 0, maxAbsHiddenDiff: 0 },
            fresh: 48, cache: {}, optimizations: [], result: { generated: 8 },
            phases: { [phase]: { projections: { tiled: 3 } }, decode: { projections: { tiledTail: 1 } } },
        }));
        const row = () => benchmarkSummary({ source, variants, turns: [{ turn: "opening" }], trials })[1];
        assert.deepEqual(row().notes, ["No compact final tile"]);
        trials[1].phases[phase].projections = { tiledTail: 4 };
        assert.equal(row().metrics.tailDispatches.median, 4);
        assert.deepEqual(row().notes, []);
        trials.push({ ...trials[1], phases: trials[0].phases });
        assert.deepEqual(row().notes, ["Compact final tile inactive in some runs"]);
    }
});

test("decode windows skip setup, never split greedy pairs, and omit the trailing single", () => {
    const trial = { decodeMode: "full", comparison: { idsMatch: true }, result: { promptTokens: 59, residentPairs: 5 },
        tokenMs: [5, 100, 100, 112, 112, 212, 212, 220, 220, 230, 230, 270] };
    // Setup at 59–60, a boundary pair at 63–64 and the single at 69 cannot contribute.
    assert.deepEqual(decodeWindows(trial), {
        32: { first: 61, last: 62, size: 2, intervals: [6] },
        64: { first: 65, last: 68, size: 2, intervals: [4, 5] },
    });
    trial.result.promptTokens = 60;
    // EOS can end a pair before both outputs are emitted.
    trial.tokenMs = trial.tokenMs.slice(0, 10);
    assert.deepEqual(decodeWindows(trial)[64], { first: 64, last: 67, size: 2, intervals: [50, 4] });
    for (const decodeMode of ["none", "mixed", "paged"]) assert.deepEqual(decodeWindows({ ...trial, decodeMode }), {});
});

test("decode timing uses total prompt length, keeps the control band and skips unmeasured positions", () => {
    const trial = { decodeMode: "partial", comparison: { idsMatch: true }, fresh: 48, result: { promptTokens: 96 },
        tokenMs: Array.from({ length: 68 }, (_, i) => i * 5) };
    const bands = decodeWindows(trial);
    assert.deepEqual(Object.keys(bands), ["96", "128"]);
    assert.equal(bands[96].first, 97);
    assert.equal(bands[96].last, 127);
    assert.deepEqual(bands[128], { first: 128, last: 159, size: 1, intervals: Array(32).fill(5) });
    trial.result.promptTokens = 29;
    assert.equal(decodeWindows(trial)[32].first, 32);
    trial.comparison.idsMatch = false;
    assert.deepEqual(decodeWindows(trial), {});
});

test("fallback adapters keep the 128 baseline and can exercise the hardware default", () => {
    const { variants } = benchmarkVariants("decode-tiles", 96, { decodeTileThreshold: 128 });
    assert.deepEqual(variants.map((v) => v.id), ["default", "decode-32", "decode-64", "decode-96"]);
    assert.deepEqual(variants.map((v) => v.decodeTileThreshold), [128, 32, 64, 96]);
    assert.equal(variants[0].label, "Default (128)");
    const other = benchmarkVariants("partial", 96, { decodeTileThreshold: 128 });
    assert.deepEqual(other.variants[0], { id: "default", label: "Default" });
    assert.equal(other.variants[1].decodeTileThreshold, undefined);
});

test("decode sweep checks actual activity and compares matching per-run medians only", () => {
    const { variants } = benchmarkVariants("decode-tiles");
    assert.deepEqual(variants.map((v) => v.decodeTileThreshold), [32, 64, 96, 128]);
    const trials = variants.map(({ id }, i) => ({
        variant: id, turn: "opening", stage: "measured", rates: { steadyTps: 100 }, decodeMode: "full", residentLayers: 2,
        comparison: { idsMatch: true, maxAbsLogitDiff: 0, maxAbsHiddenDiff: 0 },
        fresh: 61, cache: {}, optimizations: [], result: { promptTokens: 61, generated: 6, earlyTileSteps: [5, 2, 0, 0][i] },
        phases: { prefill: {} }, tokenMs: [1, 200, 202, 206, 210, 214],
    }));
    const rows = () => benchmarkSummary({ variants, turns: [{ turn: "opening" }], trials });
    assert.deepEqual(rows()[2].notes, ["No earlier tiled steps"]);
    assert.deepEqual(rows()[3].notes, []);
    assert.equal(rows()[3].metrics.earlyTileSteps.median, 0);
    assert.equal(rows()[0].metrics.earlyTileSteps.median, 5);
    assert.deepEqual(rows()[1].notes, []);
    assert.equal(rows()[1].metrics.earlyTileSteps.median, 2);
    trials.push({ ...trials[1], tokenMs: [1, 100, 102, 106, 108, 110] });
    assert.deepEqual(rows()[1].windows[64], { first: 64, last: 65, size: 1,
        ms: { n: 2, median: 3, min: 2, max: 4, changePct: -25 } });
    trials.at(-1).result = { ...trials[1].result, earlyTileSteps: 0 };
    assert.deepEqual(rows()[1].notes, ["Earlier tiling inactive in some runs"]);
    trials.at(-1).tokenMs.pop();
    assert.deepEqual(Object.keys(rows()[1].windows), ["32"]);
    trials.at(-1).residentLayers = 1;
    assert.deepEqual(rows()[1].windows, {});
    trials[2].comparison.idsMatch = false;
    assert.deepEqual(rows()[2].windows, {});
    trials[3].result.residentPairs = 2;
    assert.deepEqual(rows()[3].windows, {});
});

test("four-query comparison reports whether any eligible prefill batch ran", () => {
    const { variants } = benchmarkVariants("four-query", 96);
    assert.deepEqual(variants.map((v) => v.fourQuery), [undefined, true]);
    const trials = variants.map(({ id }) => ({
        variant: id, turn: "opening", stage: "measured", rates: { prefillTps: 5 },
        comparison: { idsMatch: true, maxAbsLogitDiff: 0, maxAbsHiddenDiff: 0 },
        fresh: 48, cache: {}, optimizations: [], result: { generated: 8 }, phases: { prefill: {} },
    }));
    const notes = () => benchmarkSummary({ experiment: "four-query", variants, turns: [{ turn: "opening" }], trials })[1].notes;
    assert.deepEqual(notes(), ["Four-query attention inactive"]);
    trials[1].result.fourQueryBatches = 1;
    assert.deepEqual(notes(), []);
});

test("queue sweep compares identical windows, aggregates phase peaks and warns about inactive controls", () => {
    const { variants } = benchmarkVariants("queue");
    assert.deepEqual(variants.map((v) => v.streamDepth), [undefined, 4, 6]);
    assert.ok(variants.every((v) => v.streamWindowBytes === undefined));
    const phase = (fences, waits, peak) => ({ streamBytes: 1024, streamFences: fences, streamWaits: waits,
        streamWaitMs: waits * 2, peakBufferBytes: peak });
    const trials = variants.map(({ id }, index) => ({
        variant: id, turn: "opening", stage: "measured", rates: { prefillTps: 5 },
        comparison: { idsMatch: true, maxAbsLogitDiff: 0, maxAbsHiddenDiff: 0 },
        fresh: 48, cache: {}, optimizations: [], result: { generated: 8 },
        phases: { prefill: phase(3 - index, 2 - index, 512), decode: phase(1, 0, 768) },
    }));
    const rows = () => benchmarkSummary({ experiment: "queue", variants, turns: [{ turn: "opening" }], trials });
    assert.deepEqual(rows().map((r) => r.metrics.streamFences.median), [4, 3, 2]);
    assert.equal(rows()[1].metrics.peakBufferBytes.median, 768);
    assert.equal(rows()[1].metrics.streamWaitMs.median, 2);
    assert.deepEqual(rows()[1].notes, []);
    const baseline = trials[0].phases;
    baseline.prefill.streamWaits = 0;
    assert.deepEqual(rows()[1].notes, ["No baseline waits"]);
    baseline.prefill.streamFences = baseline.decode.streamFences = 0;
    assert.deepEqual(rows()[1].notes, ["No baseline fences"]);
    baseline.prefill.streamBytes = baseline.decode.streamBytes = 0;
    assert.deepEqual(rows()[1].notes, ["No baseline streaming"]);
});

test("wide sweep includes only supported caps and identifies unchanged batches", () => {
    assert.throws(() => benchmarkVariants("wide", 96), /device limit/);
    const { variants } = benchmarkVariants("wide", 96, {}, [128]);
    assert.deepEqual(variants.map((v) => v.id), ["default", "wide-auto", "batch-128"]);
    const trials = variants.map(({ id }) => ({
        variant: id, turn: "opening", stage: "measured", rates: { prefillTps: 5 },
        comparison: { idsMatch: true, maxAbsLogitDiff: 0, maxAbsHiddenDiff: 0 },
        batches: [76], fresh: 76, cache: {}, optimizations: [], result: {},
        phases: { prefill: { peakBufferBytes: 512 } },
    }));
    const rows = benchmarkSummary({ variants, turns: [{ turn: "opening" }], trials });
    for (const row of rows.slice(1)) {
        assert.deepEqual(row.notes, ["Same batches"]);
        assert.equal(row.metrics.peakBufferBytes.median, 512);
    }
});

test("wide benchmark tracks live buffer peaks across phases including warm allocations", () => {
    globalThis.GPUBufferUsage ??= { MAP_READ: 1 };
    const device = { queue: { submit() {}, writeBuffer() {} }, createBuffer: ({ size }) => ({ size, destroy() {} }) };
    const counters = benchmarkCounters(device, { stats: () => ({}) }, false, null, true);
    const phases = {};
    const persistent = device.createBuffer({ size: 128 });
    counters.phase(phases, "prefill");
    const scratch = device.createBuffer({ size: 64 });
    scratch.destroy();
    scratch.destroy();
    device.createBuffer({ size: 32 });
    counters.phase(phases, "head");
    persistent.destroy();
    device.createBuffer({ size: 1 });
    counters.phase(phases);
    assert.equal(phases.prefill.peakBufferBytes, 192);
    assert.equal(phases.head.peakBufferBytes, 160);
});

test("cold and warm-up passes precede counterbalanced measurement rounds", () => {
    const { variants } = benchmarkVariants("packed", 96);
    const entries = [...benchmarkSchedule(variants, 3)];
    assert.equal(entries.length, 13);
    assert.equal(entries[0].stage, "cold");
    assert.deepEqual(entries.slice(1, 4).map((e) => e.stage), Array(3).fill("warmup"));
    const ids = (round) => entries.filter((e) => e.round === round).map((e) => e.variant.id);
    assert.deepEqual(ids(1), ["default", "packed-4", "packed-8"]);
    assert.deepEqual(ids(2), ids(1).reverse());
    assert.deepEqual(ids(3), ["packed-4", "packed-8", "default"]);
    assert.throws(() => [...benchmarkSchedule(variants, 0)], /1 to 20/);
});

test("exact replay validates both complete arrays and preserves the shared prefix", () => {
    const options = { exact: true, opening: [2, 1, 0], followup: [2, 1, 3, 5] };
    const prepare = (patch) => benchmarkPrompts(null, { ...options, ...patch }, 6, 8, 4);
    const [opening, next] = prepare();
    assert.equal(opening.chat.replyStart, 2);
    assert.deepEqual(next.chat.ids, options.followup);
    assert.equal(prepare({ followup: null }).length, 1);
    for (const bad of [[], "1", [6], [-1], [1.1]]) assert.throws(() => prepare({ opening: bad }), /token IDs/);
    assert.throws(() => prepare({ followup: [1, 1, 2, 3, 4] }), /Shorten/);
    const tokenizer = { chat: (messages) => ({ ids: messages.map((m) => m.content.length) }) };
    const turns = benchmarkPrompts(tokenizer, { opening: "ab", assistant: "c", followup: "def" }, 6, 8, 4);
    assert.deepEqual(turns.map((t) => t.chat.ids), [[2], [2, 1, 3]]);
});

test("score comparison handles masked logits, shorter replies, mismatches and invalid scores", () => {
    const reference = { ids: [3, 2], logits: [-Infinity, 1], hidden: [4, 0] };
    const compare = (changes) => benchmarkComparison(reference, { ...reference, ...changes });
    assert.equal(compare({}).idsMatch, true);
    assert.deepEqual(compare({ ids: [3], logits: [-Infinity, 0.75], hidden: [4.5, 0] }),
        { idsMatch: false, firstMismatch: 1, maxAbsLogitDiff: 0.25, maxAbsHiddenDiff: 0.5 });
    assert.equal(compare({ ids: [4, 2] }).firstMismatch, 0);
    assert.equal(compare({ ids: [3, 2, 1] }).firstMismatch, 2);
    assert.throws(() => compare({ logits: [4, 1] }), /Invalid/);
    assert.throws(() => compare({ hidden: [4, NaN] }), /Invalid/);
});

test("decode paths distinguish no generation step, EOS and eviction mid-reply", () => {
    const path = (overrides) => benchmarkDecode({ reason: "length", generated: 1, ...overrides }, 48);
    assert.equal(path({}).decodeMode, "none");
    assert.equal(path({ reason: "eos" }).decodeMode, "paged");
    assert.deepEqual(path({ generated: 3, residentSteps: 2 }), { decodeMode: "full", residentLayers: 48 });
    assert.equal(path({ reason: "eos", generated: 3, residentSteps: 2 }).decodeMode, "mixed");
    assert.deepEqual(path({ generated: 3, partialSteps: 2, partialLayers: 16 }), { decodeMode: "partial", residentLayers: 16 });
});

test("worker timing excludes prefix tokens and isolates the second token gap", () => {
    const rates = (tokenMs) => benchmarkRates({ fresh: 12, prefillMs: 200, headMs: 45, tokenMs });
    assert.deepEqual(rates([250, 450, 490, 530]), { prefillMs: 200, headMs: 45, prefillTps: 60, firstMs: 250,
        secondGapMs: 200, decodeTps: 3000 / 280, steadyTps: 25 });
    assert.equal(rates([]).firstMs, null);
    assert.equal(rates([500]).decodeTps, null);
    assert.equal(rates([500, 530]).steadyTps, null);
    assert.equal(benchmarkRates({ fresh: 0, prefillMs: 5, tokenMs: [] }).prefillTps, null);
});

test("summary excludes warm-ups and flags inactive controls, mismatches and file reads", () => {
    const { variants } = benchmarkVariants("all", 96);
    const trial = (variant, rate, bad = false) => ({
        variant, turn: "opening", stage: "measured", rates: { prefillTps: rate, steadyTps: null },
        comparison: { idsMatch: !bad, maxAbsLogitDiff: bad ? 1 : 0, maxAbsHiddenDiff: 0 },
        batches: [20], fresh: 20, cache: {}, optimizations: [], result: {},
        phases: { prefill: { fileBytes: bad ? 16 : 0, streamBytes: 0, projections: { packed4: 2 } } },
    });
    const trials = [{ ...trial("default", 100), stage: "cold", comparison: null },
        { ...trial("default", 100), stage: "warmup" }, trial("default", 3), trial("default", 5),
        trial("partial-off", 1, true), trial("batch-32", 4), trial("packed-4", 9), trial("stream-0", 5),
        trial("fusion-on", 6)];
    const rows = benchmarkSummary({ variants, turns: [{ turn: "opening" }], trials });
    assert.equal(rows.length, 6);
    assert.deepEqual(rows[0].metrics.prefillTps, { n: 2, min: 3, median: 4, max: 5 });
    assert.equal(rows[0].metrics.steadyTps, null);
    assert.equal(rows[1].metrics.prefillTps.changePct, 25);
    assert.deepEqual(rows[1].notes, ["No baseline streaming"]);
    assert.deepEqual(rows[2].notes, ["Same batches"]);
    assert.deepEqual(rows[3].notes, ["No partial decode", "File reads", "Token mismatch"]);
    assert.equal(rows[3].maxAbsLogitDiff, 1);
    assert.deepEqual(rows[4].notes, ["No paged layers fused"]);
    assert.deepEqual(rows[5].notes, ["Same packed kernel"]);
    trials.at(-1).phases.prefill.projections.pagedFfn = 1;
    assert.deepEqual(benchmarkSummary({ variants, turns: [{ turn: "opening" }], trials })[4].notes, []);
});

test("device counters separate submissions, typed writes, mapped bytes, readbacks and staging waits", async () => {
    globalThis.GPUBufferUsage ??= { MAP_READ: 1 };
    globalThis.GPUMapMode ??= { READ: 1 };
    const stats = { gpuHits: 0, ramHits: 0, fileBytes: 0, streamWindows: 0, streamBytes: 0, streamFences: 0, streamWaits: 0, streamWaitMs: 0 };
    const device = { queue: { submit() {}, writeBuffer() {} }, createBuffer: ({ size }) => ({ size, async mapAsync() {} }) };
    const counters = benchmarkCounters(device, { stats: () => ({ ...stats }) });
    const phases = {};
    counters.phase(phases, "prefill");
    device.queue.submit([]);
    device.queue.writeBuffer({}, 0, new Float32Array(10), 4, 2);
    device.queue.writeBuffer({}, 0, new ArrayBuffer(16), 4);
    device.createBuffer({ mappedAtCreation: true, size: 12 });
    const out = device.createBuffer({ usage: GPUBufferUsage.MAP_READ, size: 64 });
    stats.streamFences = 5;
    stats.streamWaits = 2;
    stats.streamWaitMs = 3.5;
    counters.projection("packed8", 5);
    counters.phase(phases, "head");
    await out.mapAsync(GPUMapMode.READ, 8);
    await out.mapAsync(GPUMapMode.READ, 0, 16);
    counters.phase(phases);
    assert.equal(phases.prefill.uploadBytes, 32);
    assert.equal(phases.prefill.projections.packed8, 5);
    assert.equal(phases.prefill.submissions, 1);
    assert.equal(phases.prefill.streamWaitMs, 3.5);
    assert.equal(phases.prefill.streamFences, 5);
    assert.equal(phases.head.streamFences, 0);
    assert.equal(phases.head.streamWaits, 0);
    assert.equal(phases.head.readbackBytes, 72);
    assert.equal(phases.head.readbacks, 2);
    assert.equal(phases.head.uploadBytes, 0);
});

for (const [experiment, flag, projection, metric, inactive] of [
    ["paired-scales", "pairedScales", "pairedDown", "pairedDispatches", "Paired FFN inactive"],
    ["fixed-q4", "fixedQ4", "fixedQ4Down", "fixedQ4Dispatches", "Fixed Q4 inactive"],
]) test(`${experiment} is opt-in and reports whole-turn peak memory and actual dispatches`, () => {
    const { variants } = benchmarkVariants(experiment, 96);
    assert.deepEqual(variants.map((v) => v.id), ["default", experiment]);
    assert.equal(variants[1][flag], true);
    assert.equal(benchmarkVariants("all", 96).variants.some((v) => v[flag]), false);
    const trials = variants.map(({ id }, i) => ({
        turn: "opening", stage: "measured", variant: id, elapsedMs: 200 - i * 10, result: { generated: 5 },
        comparison: { idsMatch: true, maxAbsLogitDiff: 0, maxAbsHiddenDiff: 0 }, rates: { steadyTps: 10 },
        cache: {}, optimizations: [], phases: { prefill: { peakBufferBytes: 5 }, head: { peakBufferBytes: 8 },
            decode: { peakBufferBytes: 7 + 4 * i, projections: i ? { [projection]: 8 } : {} } },
    }));
    const rows = () => benchmarkSummary({ experiment, variants, turns: [{ turn: "opening" }], trials });
    assert.equal(rows()[0].metrics.peakBufferBytes.median, 8);
    assert.equal(rows()[1].metrics.peakBufferBytes.median, 11);
    assert.equal(rows()[1].metrics.elapsedMs.median, 190);
    assert.equal(rows()[1].metrics[metric].median, 8);
    assert.deepEqual(rows()[1].notes, []);
    delete trials[1].phases.decode.projections[projection];
    assert.deepEqual(rows()[1].notes, [inactive]);
});

test("Fixed Q4 rejects paged runs, changing resident prefixes and missing decode activity", () => {
    const reference = { decodeMode: "partial", residentLayers: 16 };
    const trial = { ...reference, variant: "fixed-q4", phases: { decode: { projections: { fixedQ4Down: 16 } } } };
    checkFixedQ4Trial(trial, reference);
    checkFixedQ4Trial({ ...reference, variant: "default" });
    checkFixedQ4Trial({ ...trial, decodeMode: "full", residentLayers: 48 });
    for (const decodeMode of ["none", "paged", "mixed"]) {
        assert.throws(() => checkFixedQ4Trial({ ...trial, decodeMode }), /resident decode/);
    }
    assert.throws(() => checkFixedQ4Trial({ ...trial, residentLayers: 15 }, reference), /residency changed/);
    assert.throws(() => checkFixedQ4Trial({ ...trial, decodeMode: "full" }, reference), /residency changed/);
    assert.throws(() => checkFixedQ4Trial({ ...trial, phases: { prefill: trial.phases.decode } }), /No Fixed Q4/);
});

test("Fixed Q4 refuses unsuitable workloads before model or shader setup", async () => {
    const device = { features: new Set() };
    for (const [source, maxTokens] of [["paged", 8], ["partial", 1], ["full", 2], ["model", 1]]) {
        const options = { source, maxTokens, repeats: 1, experiment: "fixed-q4" };
        await assert.rejects(runGemmaBenchmark(device, [], options, new AbortController().signal, assert.fail), /three output tokens/);
    }
});

test("FFN prefill interleaves an identical control and keeps a portable reference on other paths", () => {
    for (const paths of [{}, { tiledPrefill: true }, { packedFfn: true }]) {
        const { variants } = benchmarkVariants("prefill-pairs", 96, paths);
        assert.deepEqual(variants[1], { id: "repeat", label: "Default repeat" });
        assert.deepEqual(variants.map((v) => v.ffnRows), paths.tiledPrefill || paths.packedFfn
            ? [undefined, undefined, 1, 2] : [undefined, undefined, 2]);
        const measured = [...benchmarkSchedule(variants, 2 * variants.length)].filter((v) => v.stage === "measured");
        for (const variant of variants) {
            for (let slot = 0; slot < variants.length; slot++) {
                assert.equal(measured.filter((v, i) => i % variants.length === slot && v.variant === variant).length, 2);
            }
        }
    }
    assert.ok(benchmarkVariants("all", 96).variants.every((v) => !v.ffnRows && v.id !== "repeat"));
});

test("FFN counts exclude decode, flag inactive turns and warn on unequal batches", () => {
    const { variants } = benchmarkVariants("prefill-pairs", 96, { tiledPrefill: true });
    for (const source of ["model", "micro"]) {
        const phase = source === "micro" ? "projection" : "prefill";
        const trials = variants.map(({ id }) => ({
            variant: id, turn: "opening", stage: "measured", rates: { prefillTps: 5 }, elapsedMs: 8, maxAbsDiff: 0,
            comparison: { idsMatch: true, maxAbsLogitDiff: 0, maxAbsHiddenDiff: 0 },
            fresh: 148, batches: [96, 52], cache: {}, optimizations: [], result: { generated: 8 },
            phases: { [phase]: { projections: {} }, decode: { projections: { ffnPairs: 8 } } },
        }));
        const rows = () => benchmarkSummary({ source, variants, turns: [{ turn: "opening" }], trials });
        assert.deepEqual(rows()[3].notes, ["No eligible Q4_0 FFN batches"]);
        trials[2].phases[phase].projections = { ffnSingle: 6 };
        trials[3].phases[phase].projections = { ffnPairs: 6 };
        assert.deepEqual(rows().map((r) => r.metrics.ffnRowDispatches?.median), [undefined, undefined, 6, 6]);
        assert.deepEqual(rows()[3].notes, []);
        trials[3].portableComparison = source === "micro" ? { maxAbsDiff: 1e-8 } : { maxAbsLogitDiff: 0, idsMatch: false };
        assert.equal(rows()[3].metrics.portableDiff.max, source === "micro" ? 1e-8 : 0);
        assert.equal(rows()[3].notes.includes("Portable token mismatch"), source === "model");
        trials.push({ ...trials[3], phases: trials[0].phases, batches: [74, 74] });
        assert.ok(rows()[3].notes.includes("FFN test inactive in some runs"));
        assert.equal(rows()[3].metrics.portableDiff, undefined);
        assert.equal(rows()[3].notes.includes("Different prefill batches"), source === "model");
    }
});
