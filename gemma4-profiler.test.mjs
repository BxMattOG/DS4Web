import assert from "node:assert/strict";
import { test } from "node:test";
import { benchmarkCounters } from "./gemma4-benchmark.js";
import { benchmarkSummary, benchmarkVariants } from "./gemma4-benchmark-report.js";
import { packedRows, projectionPlan } from "./gemma4-microbenchmark.js";
import { createGemmaProfiler, passesPerSet, projectionGroup, summarizeTimestamps } from "./gemma4-profiler.js";
import { decodeDense } from "./weight-layout.js";

const plan = (operation, options) => projectionPlan({
    operation, format: "Q4_0", location: "ram", batch: 1, experiment: "stream", ...options,
});

test("projection shapes, block quantization and cache budgets match Gemma 4 12B", () => {
    const ffn = plan("ffn");
    assert.deepEqual(ffn.matrices.map((m) => [m.columns, m.rows]), [[3840, 15360], [3840, 15360], [15360, 3840]]);
    assert.equal(ffn.weightBytes, 3 * 3840 * 15360 / 32 * 18);
    assert.deepEqual(ffn.budget, { ramLimit: ffn.weightBytes, gpuLimit: 0 });
    const gpu = plan("gate", { location: "gpu", format: "Q8_0", experiment: "default" });
    assert.equal(gpu.budget.gpuLimit, 3840 * 15360 / 32 * 34);
    assert.equal(gpu.budget.ramLimit, 0);
    assert.deepEqual(plan("slidingQkv").matrices.map((m) => m.rows), [4096, 2048, 2048]);
    assert.deepEqual(plan("globalQkv").matrices.map((m) => m.rows), [8192, 512]);
    assert.equal(plan("slidingOutput").matrices[0].columns, 4096);
    const block = plan("pagedFfn", { experiment: "fusion" });
    assert.equal(block.weightBytes, ffn.weightBytes + plan("slidingOutput").weightBytes);
    assert.deepEqual(block.matrices.map(projectionGroup), ["attentionOutput", "ffnGate", "ffnUp", "ffnDown"]);
    assert.throws(() => plan("ffn", { experiment: "fusion" }), /Sliding output/);
    assert.equal(plan("globalOutput").matrices[0].columns, 8192);
    assert.equal(plan("vocabulary").matrices[0].rows, 262144);
    assert.throws(() => plan("vocabulary", { batch: 8 }), /one row/);
    assert.throws(() => plan("gate", { location: "gpu" }), /RAM/);
    assert.deepEqual(plan("ffn", { experiment: "queue" }), ffn);
    assert.throws(() => plan("ffn", { location: "gpu", experiment: "queue" }), /RAM/);
    assert.throws(() => plan("down", { experiment: "packed" }), /eight/);
    assert.throws(() => plan("down", { batch: 7, experiment: "prefill-tail" }), /eight/);
    for (const batch of [8, 48, 49, 52, 56, 64, 65]) {
        assert.deepEqual(plan("ffn", { batch, experiment: "prefill-tail" }), plan("ffn", { batch }));
    }
    assert.throws(() => plan("down", { batch: 97 }), /Invalid/);
    assert.throws(() => plan("other"), /Unknown/);
});

test("Q4 and Q8 generated blocks decode to finite values and are independent of tile boundaries", () => {
    for (const format of ["Q4_0", "Q8_0"]) {
        const [gate, up] = plan("ffn", { format }).matrices;
        const all = packedRows(gate, 1200, 5);
        assert.deepEqual(all, new Uint8Array([...packedRows(gate, 1200, 2), ...packedRows(gate, 1202, 3)]));
        assert.notDeepEqual(all, packedRows(up, 1200, 5));
        const values = decodeDense(gate.type, all, gate.columns);
        assert.ok(values.every(Number.isFinite) && values.some((v) => v < 0) && values.some((v) => v > 0));
    }
    assert.deepEqual(plan("ffn").matrices.map(projectionGroup), ["ffnGate", "ffnUp", "ffnDown"]);
    assert.equal(projectionGroup({ name: "token_embd.weight" }), "vocabulary");
});

test("timestamp pairs retain nanosecond differences across large epochs and flag invalid or overlapping ranges", () => {
    const start = 2n ** 60n;
    const sample = summarizeTimestamps(["qkv", "qkv", "ffnDown"],
        [start, start + 7n, start + 10n, start + 13n, start + 18n, start + 18n], 2);
    assert.equal(sample.groups.qkv.passes, 2);
    assert.ok(Math.abs(sample.groups.qkv.ms - 0.00001) < 1e-15);
    assert.equal(sample.gapMs, 0.000008);
    assert.equal(sample.passMs, 0.00001);
    assert.equal(sample.zero, 1);
    assert.equal(sample.skipped, 2);
    const bad = summarizeTimestamps(["a", "b", "c", "d"], [0n, 0n, 9n, 8n, 100n, 110n, 105n, 130n], 0);
    assert.equal(bad.invalid, 2);
    assert.equal(bad.overlaps, 1);
    assert.equal(bad.gapMs, null);
    assert.equal(bad.passMs, 0.000035);
});

function mockDevice() {
    globalThis.GPUBufferUsage ??= { QUERY_RESOLVE: 512, COPY_SRC: 4, COPY_DST: 8, MAP_READ: 1 };
    globalThis.GPUMapMode ??= { READ: 1 };
    const calls = { maps: 0, submits: 0, sets: 0, destroyed: 0, scopes: 0 };
    const device = {
        features: new Set(["timestamp-query"]), queue: { submit() { calls.submits++; }, writeBuffer() {} },
        pushErrorScope() { calls.scopes++; }, async popErrorScope() { calls.scopes--; },
        createBuffer({ size }) {
            const data = new ArrayBuffer(size);
            return { size, data, destroy() {}, getMappedRange: () => data, unmap() { this.mapState = "unmapped"; },
                async mapAsync() { calls.maps++; this.mapState = "mapped"; } };
        },
        createQuerySet({ count }) {
            calls.sets++;
            return { times: new BigUint64Array(count), destroy: () => calls.destroyed++ };
        },
        createCommandEncoder() {
            return {
                beginComputePass({ timestampWrites } = {}) {
                    if (timestampWrites) {
                        const { querySet, beginningOfPassWriteIndex: i, endOfPassWriteIndex: j } = timestampWrites;
                        querySet.times[i] = BigInt(i + 1) * 1000000n;
                        querySet.times[j] = BigInt(j + 1) * 1000000n;
                    }
                    return { end() {} };
                },
                resolveQuerySet(set, first, count, buffer, offset) {
                    assert.equal(offset % 256, 0);
                    new BigUint64Array(buffer.data, offset, count).set(set.times.subarray(first, first + count));
                },
                copyBufferToBuffer(source, offset, target, targetOffset, size) {
                    new Uint8Array(target.data, targetOffset, size).set(new Uint8Array(source.data, offset, size));
                },
                finish() { return {}; },
            };
        },
    };
    return { device, calls };
}

test("profiling caps each phase independently and resolves once outside measured counters", async () => {
    const { device, calls } = mockDevice();
    const profile = await createGemmaProfiler(device, ["prefill", "head", "decode"], 2);
    const maxProfilePasses = passesPerSet * 2;
    const counters = benchmarkCounters(device, { stats: () => ({}) }, true, profile);
    const phases = {};
    const encoder = device.createCommandEncoder();
    counters.phase(phases, "prefill");
    for (let i = 0; i < maxProfilePasses + 1; i++) profile.begin(encoder, "qkv").end();
    counters.phase(phases, "head");
    profile.begin(encoder, { name: "output.weight" }).end();
    counters.phase(phases);
    assert.equal(await profile.finish(phases), undefined);
    assert.equal(phases.prefill.gpu.skipped, 1);
    assert.equal(phases.prefill.gpu.passMs, maxProfilePasses);
    assert.equal(phases.head.gpu.groups.vocabulary.ms, 1);
    assert.equal(phases.head.submissions, 0);
    assert.equal(phases.head.readbacks, 0);
    assert.equal(calls.submits, 1);
    assert.equal(calls.maps, 1);
    await profile.start();
    profile.destroy();
    assert.equal(calls.sets, 12);
    assert.equal(calls.destroyed, 12);
    assert.equal(calls.scopes, 0);
});

test("the 48-layer, 100-output resident profile records all 28,611 passes including paired positions", async () => {
    const { device, calls } = mockDevice();
    const profile = await createGemmaProfiler(device, ["prefill", "head", "decode"], 8, { layers: 48, maxTokens: 100 });
    assert.deepEqual(profile.initialPasses, { prefill: 16384, head: 16384, decode: 28672 });
    const phases = { prefill: {}, head: {}, decode: {} };
    const encoder = device.createCommandEncoder();
    for (const phase of ["prefill", "head"]) {
        profile.phase(phase);
        profile.begin(encoder, phase === "head" ? "vocabulary" : "qkv").end();
    }
    profile.phase("decode");
    for (let position = 52; position <= 150; position++) {
        profile.position(position);
        for (let i = 0; i < 288; i++) profile.begin(encoder, i % 6 === 1 ? "attentionKv" : "other").end();
        profile.begin(encoder, "vocabulary").end();
    }
    assert.equal(await profile.finish(phases), undefined);
    const { gpu } = phases.decode;
    assert.equal(gpu.passes, 28611);
    assert.equal(gpu.skipped, 0);
    assert.equal(gpu.invalid, 0);
    assert.deepEqual(gpu.windows.map((w) => [w.first, w.last, w.passes, w.groups.attentionKv.passes]),
        [[52, 63, 3468, 576], [64, 95, 9248, 1536], [96, 127, 9248, 1536], [128, 150, 6647, 1104]]);
    assert.equal(gpu.windows.reduce((sum, w) => sum + w.passMs, 0), gpu.passMs);
    assert.equal(phases.head.gpu.passMs, 1);
    assert.equal(phases.prefill.gpu.windows, undefined);
    assert.equal(calls.submits, 1);
    assert.equal(calls.maps, 1);
    assert.equal(calls.destroyed, 30);
    profile.destroy();
});

test("profile reservations cover the longest resident reply and bound unusually large plans", async () => {
    for (const [layers, maxTokens, sets] of [[48, 1, 8], [48, 512, 73], [512, 512, 128]]) {
        const { device, calls } = mockDevice();
        const profile = await createGemmaProfiler(device, ["decode"], 8, { layers, maxTokens });
        assert.equal(profile.initialPasses.decode, sets * passesPerSet);
        assert.equal(calls.sets, sets);
        profile.destroy();
        assert.equal(calls.destroyed, sets);
    }
});

test("an overflowing phase grows before the next trial without allocating in measured work", async () => {
    const { device, calls } = mockDevice();
    const profile = await createGemmaProfiler(device, ["prefill", "head", "decode"], 1, { layers: 2, maxTokens: 8 });
    const counters = benchmarkCounters(device, { stats: () => ({}) }, true, profile, true);
    for (const round of [1, 2]) {
        await profile.start();
        const sets = calls.sets, phases = {}, encoder = device.createCommandEncoder();
        counters.phase(phases, "prefill");
        for (let i = 0; i < passesPerSet + 1; i++) profile.begin(encoder, "qkv").end();
        counters.phase(phases, "head");
        profile.begin(encoder, "vocabulary").end();
        counters.phase(phases, "decode");
        profile.position(95);
        for (let i = 0; i < passesPerSet; i++) profile.begin(encoder, "qkv").end();
        profile.position(96);
        profile.begin(encoder, "attentionKv").end();
        // Both the resident prefix and the paged suffix report the same step.
        profile.position(96);
        profile.begin(encoder, "vocabulary").end();
        counters.phase(phases);
        assert.equal(calls.sets, sets);
        assert.equal(await profile.finish(phases), undefined);
        assert.equal(phases.head.gpu.capacity, passesPerSet);
        assert.equal(phases.prefill.gpu.capacity, passesPerSet * round);
        assert.equal(phases.decode.gpu.capacity, passesPerSet * round);
        assert.equal(phases.decode.gpu.skipped, round === 1 ? 2 : 0);
        assert.equal(phases.prefill.gpu.skipped, round === 1 ? 1 : 0);
        assert.equal(phases.head.gpu.passMs, 1);
        assert.equal(phases.decode.peakBufferBytes, 0);
        if (round === 1) assert.equal(phases.decode.gpu.windows, undefined);
        else assert.deepEqual(phases.decode.gpu.windows.map((w) => [w.first, w.last, w.passMs]),
            [[95, 95, passesPerSet], [96, 96, 2]]);
        assert.equal(calls.maps, round);
        assert.equal(calls.submits, round);
        assert.equal(calls.destroyed, calls.sets);
    }
    profile.destroy();
});

test("a replay keeps whole-phase timings but suppresses ambiguous GPU windows", async () => {
    const { device } = mockDevice();
    const profile = await createGemmaProfiler(device, ["decode"]);
    const phases = { decode: {} };
    const encoder = device.createCommandEncoder();
    profile.phase("decode");
    for (const position of [127, 128, 127, 128]) {
        profile.position(position);
        profile.begin(encoder, "attentionKv").end();
    }
    await profile.finish(phases);
    assert.equal(phases.decode.gpu.passMs, 4);
    assert.equal(phases.decode.gpu.windows, undefined);
    profile.destroy();
});

test("allocation failure during growth releases query sets and leaves host measurements available", async () => {
    const { device, calls } = mockDevice();
    const profile = await createGemmaProfiler(device, ["decode"], 1, { layers: 2, maxTokens: 8 });
    const encoder = device.createCommandEncoder();
    profile.phase("decode");
    for (let i = 0; i <= passesPerSet; i++) profile.begin(encoder, "qkv").end();
    await profile.finish({ decode: {} });
    const create = device.createQuerySet;
    device.createQuerySet = (desc) => {
        if (calls.sets === 2) throw new Error("No more query sets");
        return create(desc);
    };
    await profile.start();
    const phases = {}, counters = benchmarkCounters(device, { stats: () => ({}) }, true, profile);
    counters.phase(phases, "decode");
    profile.position(1);
    profile.begin(encoder, "qkv").end();
    device.queue.submit([]);
    counters.phase(phases);
    assert.equal(await profile.finish(phases), "GPU timing unavailable");
    assert.equal(phases.decode.gpu, undefined);
    assert.ok(phases.decode.host.firstSubmitMs >= 0);
    assert.equal(calls.destroyed, calls.sets);
    assert.equal(calls.scopes, 0);
    profile.destroy();
});

test("GPU windows report medians of per-step times only for matching, complete ranges", () => {
    const trial = (duration, skipped = 0, last = 33) => ({
        stage: "measured", variant: "default", turn: "opening", rates: { steadyTps: 1 }, fresh: 32, result: { generated: 3 },
        comparison: { idsMatch: true, maxAbsLogitDiff: 0, maxAbsHiddenDiff: 0 }, optimizations: [], cache: {},
        phases: { prefill: { host: {} }, decode: { host: {}, gpu: summarizeTimestamps(["qkv", "attentionKv"],
            [1n, 1000001n, 1000002n, 1000002n + BigInt(duration) * 1000000n], skipped,
            [{ first: 32, last, offset: 0 }]) } },
    });
    const trials = [trial(3), trial(7), trial(15, 4)];
    const rows = () => benchmarkSummary({ variants: [{ id: "default" }], turns: [{ turn: "opening" }], trials });
    const { profile, notes } = rows()[0];
    assert.deepEqual(notes, ["Incomplete GPU samples excluded"]);
    assert.deepEqual(profile.decode.coverage, { valid: 6, total: 10, completeRuns: 2, runs: 3 });
    assert.equal(profile.decode.passMs.median, 6);
    assert.deepEqual(profile.decode.windows[0].passMs, { min: 2, max: 4, n: 2, median: 3 });
    assert.equal(profile.decode.windows[0].groups.attentionKv.median, 2.5);
    trials.push(trial(1, 0, 32));
    assert.deepEqual(rows()[0].profile.decode.windows, []);
    const invalid = summarizeTimestamps(["qkv"], [0n, 0n], 0, [{ first: 32, last: 32, offset: 0 }]);
    assert.equal(invalid.windows, undefined);
});

test("normal and host-only runs work without timestamp support or profiling allocations", async () => {
    const { device, calls } = mockDevice();
    device.features.clear();
    assert.equal(await createGemmaProfiler(device, ["projection"]), null);
    assert.equal(calls.sets, 0);
    device.features.add("timestamp-query");
    device.createQuerySet = () => { throw new Error("Unsupported"); };
    assert.equal(await createGemmaProfiler(device, ["projection"]), null);
    assert.equal(calls.scopes, 0);
    const counters = benchmarkCounters(device, { stats: () => ({}) }, true);
    const phases = {};
    counters.phase(phases, "projection");
    device.queue.submit([]);
    const input = device.createBuffer({ size: 16, usage: 0, mappedAtCreation: true });
    input.unmap();
    await counters.drain(Promise.resolve());
    const read = device.createBuffer({ size: 8, usage: GPUBufferUsage.MAP_READ });
    await read.mapAsync(GPUMapMode.READ);
    counters.phase(phases);
    assert.equal(phases.projection.gpu, undefined);
    assert.ok(phases.projection.host.firstSubmitMs >= 0);
    assert.ok(phases.projection.host.mapWaitMs >= 0);
    assert.ok(phases.projection.host.drainWaitMs >= 0);
    assert.ok(phases.projection.host.mappedUploadMs >= 0);
    assert.equal(phases.projection.mappedUploadBytes, 16);
    assert.equal(phases.projection.submissions, 1);
});

test("projection medians exclude cold work and incomplete timestamps while retaining host data", () => {
    const { variants } = benchmarkVariants("stream");
    const trial = (elapsedMs, skipped) => ({
        stage: "measured", variant: "default", maxAbsDiff: 0, elapsedMs, rowsPerSecond: 1000 / elapsedMs,
        phases: { projection: { host: { mapWaitMs: elapsedMs }, streamBytes: 64, streamWindows: 2,
            gpu: summarizeTimestamps(["ffnGate"], [1n, 1000001n], skipped) } },
    });
    const rows = benchmarkSummary({ source: "micro", variants, trials: [
        { ...trial(500, 0), stage: "cold" }, trial(5, 0), trial(7, 1), { ...trial(9, 0), variant: "stream-8" },
    ] });
    assert.equal(rows[0].metrics.elapsedMs.median, 6);
    assert.equal(rows[1].metrics.elapsedMs.changePct, 50);
    assert.equal(rows[0].profile.projection.passMs.n, 1);
    assert.equal(rows[0].profile.projection.host.mapWaitMs.n, 2);
    assert.deepEqual(rows[0].notes, ["Incomplete GPU samples excluded"]);
    assert.deepEqual(rows[1].notes, ["Same stream window count"]);
});

test("the two-row microbenchmark only accepts eligible Q4 FFN projections", () => {
    const experiment = "prefill-pairs";
    for (const operation of ["gate", "down", "ffn"]) {
        for (const batch of [8, 24, 33, 48, 49, 52, 95, 96]) {
            assert.deepEqual(plan(operation, { experiment, batch }), plan(operation, { batch }));
        }
        for (const batch of [1, 7, 9, 17, 31]) assert.throws(() => plan(operation, { experiment, batch }), /Q4_0 FFN/);
        assert.throws(() => plan(operation, { experiment, format: "Q8_0", batch: 48 }), /Q4_0 FFN/);
    }
    for (const operation of ["slidingQkv", "globalOutput", "pagedFfn"]) {
        assert.throws(() => plan(operation, { experiment, batch: 48 }), /Q4_0 FFN/);
    }
});
