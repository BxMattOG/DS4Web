import assert from "node:assert/strict";
import { test } from "node:test";
import { loadModel } from "./flash-weights.js";
import { createGemmaHistory, gemmaKvBytes } from "./gemma4-attention.js";
import { generateGemma } from "./gemma4-engine.js";
import { makeGemmaFixture, gemmaScalarProjection } from "./gemma4-fixture.js";
import { bindGemmaCheckpoint, gemmaCheckpointLayout } from "./gemma4-kv.js";
import { gemmaKvView } from "./gemma4-kv-format.js";
import { createGemmaDecoder } from "./gemma4-layer.js";
import { uploadGemmaKv } from "./gemma4-prefill.js";
import { gemmaResidentKvPlan } from "./gemma4-resident.js";
import { gemmaShape } from "./gemma4-weights.js";
import { encodeHalf } from "./numeric.js";

const key = new Uint8Array(32).fill(5);
const kernels = { gemmaMatvec: gemmaScalarProjection, gemmaAttention: (queries) => queries };

function directory() {
    const store = { opens: 0, writes: 0, aborts: 0, async getFileHandle(name, options) {
        store.opens++;
        if (!store.file && !options?.create) throw new DOMException("Missing", "NotFoundError");
        return { getFile: async () => store.file, async createWritable({ mode }) {
            assert.equal(mode, "exclusive");
            const chunks = [];
            return {
                write(data) { chunks.push(data.slice()); store.onWrite?.(); },
                close() { store.file = new Blob(chunks); store.writes++; },
                abort() { store.aborts++; },
            };
        } };
    } };
    return store;
}

async function fixture() {
    const { file, shape } = makeGemmaFixture();
    return loadModel(file, shape);
}

test("12B host pages, resident capacity and exact disk cutoff use the selected KV width", () => {
    const model = { shape: gemmaShape };
    const limits = { maxBufferSize: 256 * 1024 ** 2, maxStorageBufferBindingSize: 128 * 1024 ** 2,
        minStorageBufferOffsetAlignment: 256 };
    const cp = bindGemmaCheckpoint(directory(), key, undefined, { prefix: true });
    for (const half of [false, true]) {
        const n = half ? 780 : 390;
        assert.equal(cp.saveLength(model, 8192, half), n);
        assert.equal(cp.saveLength(model, n, half), n);
        assert.ok(gemmaCheckpointLayout(model, n, half).size <= 256 * 1024 ** 2);
        assert.ok(gemmaCheckpointLayout(model, n + 1, half).size > 256 * 1024 ** 2);
        assert.equal(gemmaKvBytes(gemmaShape, 4096, 32, half), (half ? 464 : 928) * 1024 ** 2);
        const histories = createGemmaDecoder({}, model, undefined, half).histories;
        const plan = gemmaResidentKvPlan(histories, gemmaShape.heads, limits, gemmaShape.context);
        assert.equal(plan.capacity, half ? 45056 : 12288);
    }
});

test("FP16 pages preserve exact words through restore, wrap, rewind and partial GPU uploads", () => {
    const h = createGemmaHistory(2, 1, 8, true);
    for (let i = 0; i < 136; i++) h.append(i, [i, -i], [i / 2, -i / 2]);
    assert.equal(h.rewindReserveBytes(135, 136, 264), 256 * 4 * 2);
    h.protectRewind(135, 136);
    h.commit(136);
    for (let i = 136; i < 264; i++) h.append(i, [i, i], [0, 0]);
    h.commit(264);
    h.rewind(135);
    const uploads = [];
    uploadGemmaKv({ queue: { writeBuffer(_, offset, data) {
        assert.ok(data instanceof Uint16Array);
        uploads.push([offset, ...data]);
    } } }, h, 127, 135, {}, 8);
    assert.deepEqual(uploads.map(([offset, ...data]) => [offset, data.length]), [[56, 4], [0, 28]]);
    const bits = Uint16Array.from(uploads.flatMap(([, ...data]) => data));
    const copy = createGemmaHistory(2, 1, 8, true);
    copy.restore(127, bits, 135);
    assert.deepEqual([...copy.range(127, 135)], [...h.range(127, 135)]);
    assert.equal(bits[0], encodeHalf(127));
    assert.throws(() => copy.append(135, [1e6, 0], [1, 0]), /FP16/);
    assert.equal(copy.end, 135);
    for (const bits of [0xfc00, 0x7c00, 0x7e01]) {
        assert.throws(() => gemmaKvView(Uint16Array.of(0, bits).buffer, 0, 4, true), /Nonfinite/);
    }
});

test("portable FP16 conversion also works without Float16Array", () => {
    const native = globalThis.Float16Array;
    try {
        globalThis.Float16Array = undefined;
        const h = createGemmaHistory(2, 1, 0, true);
        h.append(0, [1 + 2 ** -11, 2 ** -24], [-0, -65504]);
        assert.deepEqual([...h.range(0, 1)][0][1], Float32Array.of(1, 2 ** -24, -0, -65504));
    } finally { globalThis.Float16Array = native; }
});

for (const half of [false, true]) {
    test(`FP${half ? 16 : 32} checkpoint uses the hidden row at a mid-batch cutoff before sliding eviction`, async () => {
        const model = await fixture(), store = directory(), reports = [], n = 133;
        const limit = gemmaCheckpointLayout(model, n, half).size;
        const checkpoint = bindGemmaCheckpoint(store, key, undefined, { prefix: true, limit });
        const messages = [{ role: "user", content: "hello ".repeat(70) }];
        const options = { messages, maxTokens: 1, checkpoint, gemmaHalfKv: half, onCheckpoint: (s) => reports.push(s) };
        const first = {}, next = {};
        // Save inside a wide batch, then restore and verify with the 32-row path.
        await generateGemma({ ...kernels, gemmaPrefillRows: 96 }, model, { ...options, promptCache: first });
        assert.ok(first.prefix.ids.length > n);
        assert.match(reports[0], /first 133 of/);
        assert.equal(store.file.size, limit);
        const restored = createGemmaDecoder(kernels, model, undefined, half);
        const saved = await checkpoint.read(model, first.prefix.ids, restored);
        assert.equal(saved.position, n);
        const direct = { tokenizer: { ...first.tokenizer, chat: () => ({
            ids: first.prefix.ids.slice(0, n), embeddings: new Map(), visionEnds: new Map(), replyStart: 0,
        }) } };
        await generateGemma(kernels, model, { ...options, checkpoint: null, promptCache: direct });
        assert.deepEqual(saved.hidden, direct.prefix.hidden);
        for (const [i, history] of restored.histories.entries()) {
            const start = history.window ? n - history.window : 0;
            assert.deepEqual([...history.storageRange(start, n)], [...direct.prefix.decoder.histories[i].storageRange(start, n)]);
        }
        let resumed;
        await generateGemma(kernels, model, { ...options, promptCache: next, onPrefillStart: (position) => resumed = position });
        assert.equal(resumed, n);
        assert.deepEqual(next.prefix.hidden, first.prefix.hidden);
        assert.equal(store.writes, 1);
        assert.equal(await checkpoint.read(model, first.prefix.ids, createGemmaDecoder(kernels, model, undefined, !half)), null);
    });
}

test("oversized prompts skip verification on a miss but can still restore a shorter verified prefix", async () => {
    const model = await fixture(), store = directory(), ids = [1, 2, 3];
    let scans = 0;
    const limit = gemmaCheckpointLayout(model, 2).size;
    const open = (value) => bindGemmaCheckpoint(store, async () => { scans++; return value; }, undefined, { limit });
    const decoder = () => createGemmaDecoder(kernels, model);
    const cp = open(key);
    assert.equal(cp.saveLength(model, ids.length), 0);
    assert.equal(await cp.read(model, ids, decoder()), null);
    assert.equal(await cp.write(model, ids, decoder(), null), false);
    assert.equal(scans, 0);
    const source = decoder();
    for (const h of source.histories) h.restore(0, new Float32Array(2 * h.stride), 2);
    const hidden = new Float32Array(model.shape.embedding);
    await cp.write(model, ids.slice(0, 2), source, hidden);
    assert.equal(scans, 1);
    assert.equal(await open(key).read(model, [9, 2], decoder()), null);
    assert.equal(scans, 1);
    const target = decoder();
    assert.equal(await open(new Uint8Array(32)).read(model, ids, target), null);
    assert.ok(target.histories.every((h) => h.end === 0));
    assert.equal(scans, 2);
    assert.equal((await open(key).read(model, ids, target)).position, 2);
    assert.equal(scans, 3);
    const controller = new AbortController();
    store.onWrite = () => controller.abort();
    const before = store.file;
    await assert.rejects(bindGemmaCheckpoint(store, key, controller.signal).write(model, [1, 2], source, hidden), { name: "AbortError" });
    assert.equal(store.aborts, 1);
    assert.equal(store.file, before);
    store.file = store.file.slice(0, -1);
    await assert.rejects(cp.read(model, ids, decoder()), /Truncated/);
});

test("precision changes discard in-memory prefixes and budget the requested format", async () => {
    const model = await fixture(), promptCache = {};
    const options = { messages: [{ role: "user", content: "hello" }], maxTokens: 1, promptCache };
    const first = await generateGemma(kernels, model, options);
    const kvLimit = gemmaKvBytes(model.shape, first.promptTokens + 1, 32, true);
    await assert.rejects(generateGemma(kernels, model, { ...options, kvLimit }), /budget exceeded/);
    const compact = { ...options, kvLimit, gemmaHalfKv: true };
    assert.equal((await generateGemma(kernels, model, compact)).reusedPromptTokens, undefined);
    assert.ok(promptCache.prefix.decoder.histories.every((h) => h.half));
    assert.equal((await generateGemma(kernels, model, compact)).reusedPromptTokens, first.promptTokens);
    assert.equal((await generateGemma(kernels, model, options)).reusedPromptTokens, undefined);
    assert.ok(promptCache.prefix.decoder.histories.every((h) => !h.half));
});

test("nonfinite FP16 checkpoint data is discarded and the prompt is recomputed", async () => {
    const store = directory(), model = await fixture(), reports = [];
    const checkpoint = bindGemmaCheckpoint(store, key);
    const options = { checkpoint, gemmaHalfKv: true, messages: [{ role: "user", content: "hello" }], maxTokens: 1 };
    const first = {}, next = {};
    await generateGemma(kernels, model, { ...options, promptCache: first });
    store.file = new Blob([store.file.slice(0, -2), Uint16Array.of(0x7e00)]);
    await generateGemma(kernels, model, { ...options, promptCache: next, onCheckpoint: (s) => reports.push(s) });
    assert.match(reports[0], /skipped.*Nonfinite/);
    assert.equal(store.writes, 2);
    assert.deepEqual(next.prefix.hidden, first.prefix.hidden);
});

test("paged fusion fallback after attention preserves KV and mode changes invalidate prompt reuse", async () => {
    const model = await fixture(), promptCache = {};
    let attempts = 0, attentions = 0;
    const runtime = {
        ...kernels,
        gemmaAttention(queries) { attentions++; return queries; },
        gemmaPagedFfn(tensors, mixed, { rows }) {
            attempts++;
            assert.equal(tensors.length, 4);
            assert.equal(mixed.length, rows.length);
            return null;
        },
    };
    const options = { messages: [{ role: "user", content: "hello" }], maxTokens: 3 };
    const run = async (gemmaPagedFusion) => {
        const ids = [], cache = {};
        const result = await generateGemma(runtime, model, { ...options, gemmaPagedFusion, promptCache: cache,
            onToken({ id }) { if (id !== undefined) ids.push(id); } });
        return { result, ids, hidden: cache.prefix.hidden, ends: cache.prefix.decoder.histories.map((h) => h.end) };
    };
    const baseline = await run(false);
    assert.equal(attempts, 0);
    const count = attentions;
    const fallback = await run(true);
    assert.equal(attempts, count);
    assert.equal(attentions, 2 * count);
    assert.equal(fallback.result.pagedFusions, 0);
    assert.deepEqual(fallback.ids, baseline.ids);
    assert.deepEqual(fallback.hidden, baseline.hidden);
    assert.deepEqual(fallback.ends, baseline.ends);

    runtime.gemmaPagedFfn = (_, mixed, { rows }) => rows;
    const request = { ...options, maxTokens: 1, promptCache, gemmaPagedFusion: true };
    const fused = await generateGemma(runtime, model, request);
    assert.equal(fused.pagedFusions, model.layers.length);
    const repeated = await generateGemma(runtime, model, request);
    assert.equal(repeated.reusedPromptTokens, fused.promptTokens);
    assert.equal(repeated.pagedFusions, 0);
    const changed = await generateGemma(runtime, model, { ...request, gemmaPagedFusion: false });
    assert.equal(changed.reusedPromptTokens, undefined);
    assert.equal(changed.pagedFusions, undefined);
});

test("four-query prefill is opt-in, skips short batches and never reaches decode", async () => {
    const model = await fixture(), promptCache = {}, tile = {};
    let builds = 0;
    const calls = [];
    const runtime = {
        ...kernels, gemmaPrefillRows: 32,
        gemmaQueryTile(half) { builds++; assert.equal(half, false); return tile; },
        gemmaAttention(queries, history, ranges, wide, selected) {
            calls.push([queries.length, selected === tile]);
            return queries;
        },
    };
    const run = (n, enabled) => {
        calls.length = 0;
        promptCache.tokenizer = { chat: () => ({ ids: Array(n).fill(275), embeddings: new Map(), visionEnds: new Map() }),
            stop: () => false, bytes: () => new Uint8Array() };
        return generateGemma(runtime, model, { messages: [], maxTokens: 2, gemmaFourQuery: enabled, promptCache });
    };
    const standard = await run(35);
    assert.equal(standard.fourQueryBatches, undefined);
    assert.equal(builds, 0);
    assert.ok(calls.every(([, tiled]) => !tiled));
    const active = await run(35, true);
    assert.equal(active.reusedPromptTokens, undefined);
    assert.equal(active.fourQueryBatches, 1);
    assert.equal(builds, 1);
    assert.deepEqual(calls, [[32, true], [32, true], [3, false], [3, false], [1, false], [1, false]]);
    assert.equal((await run(35, true)).fourQueryBatches, 0);
    assert.equal(builds, 1);
    assert.equal((await run(35, false)).reusedPromptTokens, undefined);
    assert.equal((await run(7, true)).fourQueryBatches, 0);
    assert.equal(builds, 1);
});

test("unavailable four-query pipelines fall back once before any layer appends KV", async (t) => {
    const model = await fixture(), messages = [{ role: "user", content: "hello ".repeat(24) }];
    const warnings = [], notes = [];
    t.mock.method(console, "warn", (...args) => warnings.push(args));
    const promptCache = {};
    const runtime = { ...kernels, gemmaQueryTile() { throw new Error("compile failed"); } };
    const result = await generateGemma(runtime, model, { messages, maxTokens: 1, promptCache,
        gemmaFourQuery: true, onOptimization: (message) => notes.push(message) });
    assert.ok(result.promptTokens > 32);
    assert.equal(result.fourQueryBatches, 0);
    assert.equal(warnings.length, 1);
    assert.equal(notes.length, 1);
    assert.ok(promptCache.prefix.decoder.histories.every((h) => h.end === result.promptTokens));
});

test("disk checkpoints distinguish prefill and fusion modes for both KV precisions", async () => {
    const model = await fixture(), messages = [{ role: "user", content: "hello" }];
    for (const half of [false, true]) {
        for (const [fusion, tile] of [[false, false], [false, true], [true, false], [true, true]]) {
            const checkpoint = bindGemmaCheckpoint(directory(), key);
            const promptCache = {};
            const result = await generateGemma(kernels, model, {
                messages, promptCache, maxTokens: 1, checkpoint, gemmaHalfKv: half, gemmaPagedFusion: fusion, gemmaFourQuery: tile,
            });
            for (const [variant, fourQuery] of [[fusion, tile], [!fusion, tile], [fusion, !tile]]) {
                const decoder = createGemmaDecoder(kernels, model, undefined, half, variant, fourQuery);
                const restored = await checkpoint.read(model, promptCache.prefix.ids, decoder);
                if (variant === fusion && fourQuery === tile) assert.equal(restored.position, result.promptTokens);
                else assert.equal(restored, null);
            }
        }
    }
});
