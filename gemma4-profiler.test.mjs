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
