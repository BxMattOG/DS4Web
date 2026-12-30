import assert from "node:assert/strict";
import { test } from "node:test";
import { loadModel } from "./flash-weights.js";
import { createGemmaHistory, gemmaKvBytes } from "./gemma4-attention.js";
import { gemmaBatchEnd, gemmaWideBatch, generateGemma } from "./gemma4-engine.js";
import { makeGemmaFixture } from "./gemma4-fixture.js";
import { gemmaResidentKvPlan } from "./gemma4-resident.js";
import { createGemmaTokenizer } from "./gemma4-tokenizer.js";
import { gemmaShape } from "./gemma4-weights.js";
import { bindGemmaPrefillKv, createGemmaPrefillKv } from "./gemma4-prefill.js";
import { WebGpuMemoryError } from "./gpu-dispatch.js";

globalThis.GPUBufferUsage ??= { STORAGE: 1, COPY_SRC: 2, COPY_DST: 4 };

function mockDevice() {
    const buffers = [], uploads = [];
    function make(size) {
        const data = new Float32Array(size / 4);
        return { data, size, destroyed: false, destroy() { this.destroyed = true; } };
    }
    const device = {
        limits: { minStorageBufferOffsetAlignment: 256, maxBufferSize: 256 * 1024 ** 2, maxStorageBufferBindingSize: 128 * 1024 ** 2 },
        createBuffer({ size }) {
            const buffer = make(size);
            buffers.push(buffer);
            return buffer;
        },
        queue: { writeBuffer(buffer, offset, data) {
            assert.ok(!buffer.destroyed);
            buffer.data.set(data, offset / 4);
            uploads.push(data.byteLength);
        } },
    };
    return { device, make, buffers, uploads };
}

function geometry(history, batch) {
    const { end, stride, window } = history;
    const first = window ? Math.max(0, end + 1 - window) : 0;
    return { first, end, history, stride, window, kvBytes: (end + batch - first) * stride * 4,
        historyBytes: batch * stride * 4 };
}

function append(history, count) {
    for (let i = 0; i < count; i++) {
        const pos = history.end;
        history.append(pos, [pos + 1], [-pos - 1]);
    }
    history.commit(history.end);
}

test("sliding prefill retains the earliest query's window and reads new rows in order across wraps", () => {
    const { device, make, buffers, uploads } = mockDevice();
    const history = createGemmaHistory(1, 1, 11);
    const retained = createGemmaPrefillKv(device, 410, 13);
    append(history, 125); // Restore a prefix that crosses a host page boundary on the first append.
    let wraps = 0;
    for (const batch of [9, 13, 11, 8, ...Array(18).fill(13), 10]) {
        const g = geometry(history, batch);
        const binding = bindGemmaPrefillKv(device, g, make, retained);
        const { buffer, slot, base } = binding;
        const rows = buffer.size / 8;
        assert.equal(rows, 11 - 1 + 13);
        assert.equal(slot, (g.end - base) % rows);
        // Dispatch writes every new KV before attention reads any of the old rows.
        for (let i = 0; i < batch; i++) {
            const x = g.end + i + 1;
            buffer.data.set([x, -x], ((slot + i) % rows) * 2);
        }
        for (let pos = g.first; pos < g.end + batch; pos++) {
            assert.ok(pos >= base && pos - base < 2 * rows);
            assert.equal(buffer.data[((pos - base) % rows) * 2], pos + 1);
        }
        const target = make(g.historyBytes + 16);
        const encoder = { copyBufferToBuffer(source, from, dest, to, bytes) {
            if (from === 0 && to !== 16) wraps++;
            dest.data.set(source.data.subarray(from / 4, (from + bytes) / 4), to / 4);
        } };
        binding.read(encoder, target, 16);
        const expected = Array.from({ length: batch }, (_, i) => [g.end + i + 1, -g.end - i - 1]).flat();
        assert.deepEqual([...target.data.subarray(4)], expected);
        binding.commit();
        append(history, batch);
    }
    assert.equal(history.end, 410);
    assert.ok(wraps > 3);
    assert.equal(buffers.length, 1);
    assert.deepEqual(uploads, [10 * 8]);
    assert.equal(retained.release().peakBytes, 23 * 8);
    assert.ok(buffers[0].destroyed);
});

test("global KV is seeded once across host pages and reseeded after a non-fused gap", () => {
    const { device, make, uploads, buffers } = mockDevice();
    const history = createGemmaHistory(1, 1, 0);
    const retained = createGemmaPrefillKv(device, 280, 32);
    append(history, 160);
    for (const end of [160, 192, 232, 264]) {
        if (history.end < end) append(history, end - history.end);
        const batch = Math.min(32, 280 - end);
        const binding = bindGemmaPrefillKv(device, geometry(history, batch), make, retained);
        assert.equal(binding.base, 0);
        assert.equal(binding.slot, end);
        binding.commit();
        append(history, batch);
    }
    assert.deepEqual(uploads, [128 * 8, 32 * 8, 128 * 8, 104 * 8]);
    assert.equal(buffers.length, 1);
    assert.deepEqual(retained.release(), {
        uploadedBytes: (160 + 232) * 8, reusedBytes: (192 + 264) * 8, peakBytes: 280 * 8,
    });
});

test("separate histories, skipped commits and memory pressure all preserve a host fallback", () => {
    const { device, make, buffers, uploads } = mockDevice();
    const a = createGemmaHistory(1, 1, 0), b = createGemmaHistory(1, 1, 0);
    const retained = createGemmaPrefillKv(device, 128, 16, 128 * 8);
    const bind = (h) => bindGemmaPrefillKv(device, geometry(h, 16), make, retained);
    const initial = bind(a); // No commit after a failed submission.
    append(a, 16);
    append(b, 16);
    const retry = bind(a);
    assert.equal(retry.buffer, initial.buffer);
    retry.commit();
    assert.notEqual(bind(b).buffer, initial.buffer);
    assert.equal(retained.bytes, 128 * 8);
    assert.deepEqual(uploads, [128, 128]);
    append(a, 16);
    retained.release();
    assert.equal(retained.bytes, 0);
    assert.ok(buffers[0].destroyed);
    assert.notEqual(bind(a).buffer, initial.buffer);
    assert.deepEqual(uploads, [128, 128, 256]);
    assert.equal(buffers.length, 1);
    assert.equal(retained.release().reusedBytes, 0);
});

test("slab sizes respect the prompt, binding, per-layer and total budgets", () => {
    const allocated = [];
    const device = {
        limits: { maxBufferSize: 256 * 1024 ** 2, maxStorageBufferBindingSize: 128 * 1024 ** 2 },
        createBuffer({ size }) { allocated.push(size); return { destroy() {} }; },
    };
    const global = () => geometry(createGemmaHistory(512, 1, 0), 32);
    const retained = createGemmaPrefillKv(device, 16384, 32);
    for (let i = 0; i < 32; i++) assert.ok(retained.acquire(global(), 1));
    assert.equal(retained.acquire(global(), 1), null);
    assert.equal(retained.release().peakBytes, 1024 ** 3);
    assert.ok(allocated.every((size) => size === 32 * 1024 ** 2));
    device.limits.maxStorageBufferBindingSize = 1024 ** 2;
    const small = createGemmaPrefillKv(device, 4096, 32);
    assert.equal(small.acquire(global(), 1).rows, 256);
    small.release();
    const tail = createGemmaPrefillKv(device, 39, 32);
    assert.equal(tail.acquire(global(), 1), null);
    assert.equal(tail.release().peakBytes, 0);
});

test("global KV is released as soon as the next batch would exceed the binding limit", () => {
    const { device, make, buffers } = mockDevice();
    device.limits.maxStorageBufferBindingSize = 70 * 8;
    const retained = createGemmaPrefillKv(device, 4096, 32);
    const history = createGemmaHistory(1, 1, 0);
    bindGemmaPrefillKv(device, geometry(history, 32), make, retained).commit();
    assert.equal(retained.bytes, 70 * 8);
    append(history, 32);
    bindGemmaPrefillKv(device, geometry(history, 32), make, retained).commit();
    assert.equal(retained.bytes, 0);
    assert.ok(buffers[0].destroyed);
});

test("wide text chunks minimize passes and leave at least eight rows for fusion", () => {
    const text = new Map();
    for (const start of [0, 133]) for (const cap of [96, 128, 160, 192]) {
        for (let rows = 1; rows <= 4096; rows++) {
            const total = start + rows;
            let position = start, count = 0;
            while (position < total) {
                const end = gemmaBatchEnd(position, total, text, cap);
                assert.ok(end > position && end <= total && end - position <= cap);
                if (rows >= 8) assert.ok(end - position >= 8);
                if (end < total) assert.equal((end - position) % 8, 0);
                count++;
                position = end;
            }
            assert.equal(count, Math.ceil(rows / cap));
        }
    }
    assert.equal(gemmaBatchEnd(0, 97, text, 96), 88);
    assert.equal(gemmaBatchEnd(0, 33, text, 32), 32);
    const media = new Map([[94, 99]]);
    assert.equal(gemmaBatchEnd(0, 100, media, 96), 94);
    assert.equal(gemmaBatchEnd(94, 100, media, 96), 99);
});

test("adaptive caps minimize scans and preserve host KV capacity in both precisions", () => {
    for (const half of [false, true]) {
        const budget = (rows) => gemmaKvBytes(gemmaShape, 4096, rows, half);
        const plan = (n, limit = budget(192), choices = [128, 160, 192]) =>
            gemmaWideBatch(gemmaShape, n, 4096, half, limit, choices);
        for (const [fresh, cap] of [[0, 96], [76, 96], [96, 96], [97, 128], [156, 160], [191, 192],
            [193, 128], [257, 160], [615, 160], [4096, 192]]) assert.equal(plan(fresh), cap);
        assert.equal(budget(128), budget(96));
        assert.equal(budget(192) - budget(96), (half ? 40 : 80) * 1024 ** 2);
        assert.equal(plan(156, budget(96)), 96);
        assert.equal(plan(4096, budget(96)), 128);
        assert.equal(plan(4096, budget(192), [128, 160]), 160);
        assert.equal(plan(4096, budget(192), []), 96);
    }
});

async function wideFixture() {
    const { file, shape } = makeGemmaFixture(), model = await loadModel(file, shape);
    const kernels = {
        gemmaPrefillRows: 96, gemmaWideRows: () => [128, 160, 192], gemmaWeightLimit: () => 6144,
        gemmaMatvec: (tensor, inputs) => inputs.map(() => new Float32Array(tensor.rows)),
        gemmaAttention: (queries) => queries,
        gemmaFfn: (gate, up, down, inputs) => inputs.map(() => new Float32Array(down.rows)),
    };
    async function run(ids, options = {}, promptCache = {}) {
        const batches = [], notes = [];
        promptCache.tokenizer = { ...createGemmaTokenizer(model),
            chat: () => ({ ids, embeddings: new Map(), visionEnds: new Map(), replyStart: 72 }) };
        const result = await generateGemma(kernels, model, {
            promptCache, maxTokens: 1, gemmaWidePrefill: true, ...options,
            onOptimization: (message) => notes.push(message),
            onProgress({ stage, layer, current, first }) {
                if (stage === "prefill" && !layer) batches.push(current - first + 1);
            },
        });
        return { result, batches, notes, promptCache };
    }
    return { kernels, model, run };
}

test("wide text is opt-in and selects the cap after memory or disk prefix reuse", async () => {
    const { kernels, model, run } = await wideFixture();
    const ids = Array(228).fill(2);
    const { promptCache } = await run([...ids.slice(0, 72), 3, 3, 3, 3], { gemmaWidePrefill: false });
    const ffn = kernels.gemmaFfn, widths = [];
    kernels.gemmaFfn = (...args) => { widths.push(args[3].length); return ffn(...args); };
    const next = await run(ids, {}, promptCache);
    assert.deepEqual(next.batches, [156]);
    assert.deepEqual(widths, [156, 156]);
    assert.equal(next.result.reusedPromptTokens, 72);
    assert.match(next.notes[0], /160 rows/);
    const checkpoint = {
        read(model, tokens, decoder) {
            for (const h of decoder.histories) {
                const start = h.window ? 72 - h.window : 0;
                h.restore(start, new Float32Array((72 - start) * h.stride), 72);
            }
            return { position: 72 };
        },
        write() {},
    };
    assert.deepEqual((await run(ids, { checkpoint })).batches, [156]);
    assert.deepEqual((await run(ids, { gemmaWidePrefill: false })).batches, [96, 96, 36]);
    assert.deepEqual((await run(ids, { assistant: model })).batches, [96, 96, 36]);
    assert.deepEqual((await run(ids, { gemmaMedia: [{}] })).batches, [...Array(7).fill(32), 4]);
    // The full layer set fits, even though the tied output head does not.
    kernels.gemmaWeightLimit = () => 16384;
    assert.deepEqual((await run(ids)).batches, [96, 96, 36]);
    kernels.gemmaWeightLimit = () => 0;
    assert.deepEqual((await run(ids)).batches, [96, 96, 36]);
});

test("adaptive batches leave the default rewind reservation intact", async () => {
    const { model, run } = await wideFixture();
    const ids = Array(300).fill(2);
    const page = 128 * model.shape.widths[1] * model.shape.kvHeads[1] * 8;
    const kvLimit = gemmaKvBytes(model.shape, ids.length + 1, 96) + 2 * page;
    const { batches, promptCache } = await run(ids, { kvLimit });
    assert.deepEqual(batches, [96, 96, 96, 12]);
    assert.equal((await run([...ids.slice(0, 72), 3], {}, promptCache)).result.reusedPromptTokens, 72);
    assert.deepEqual((await run(ids)).batches, [160, 140]);
});

test("wide allocation retries preserve committed KV through the 96 and 32 row fallbacks", async () => {
    const { kernels, run } = await wideFixture();
    kernels.gemmaAttention = (queries, history) => {
        if (!history.window && history.end > 192 && queries.length > 32) throw new WebGpuMemoryError("allocation");
        return queries;
    };
    const { batches, promptCache, notes } = await run(Array(352).fill(2));
    assert.deepEqual(batches, [192, 160, 96, 32, 32, 32, 32, 32]);
    assert.deepEqual(promptCache.prefix.decoder.histories.map((h) => h.end), [352, 352]);
    assert.match(notes[1], /96-row/);
    assert.match(notes[2], /32-row/);
});

test("discarding wide prefill writes keeps protected sliding pages available for prompt rewind", () => {
    const history = createGemmaHistory(1, 1, 8);
    history.protectRewind(135, 192);
    append(history, 192);
    for (let i = 192; i < 288; i++) history.append(i, [0], [0]);
    history.discardUncommitted(192);
    assert.equal(history.end, 192);
    assert.throws(() => history.discardUncommitted(135));
    append(history, 32);
    history.rewind(135);
    assert.deepEqual([...history.range(127, 128)][0][1], Float32Array.of(128, -128));
});

test("a failed wide batch rolls back just the in-flight KV and retries once at 32 rows", async () => {
    const { file, shape } = makeGemmaFixture(), model = await loadModel(file, shape);
    for (const mode of ["retry", "exhausted", "validation", "cancel"]) {
        const control = new AbortController(), events = [], promptCache = {};
        const run = generateGemma({
            gemmaPrefillRows: 96,
            beginGemmaPrefill(total, rows) { events.push([total, rows]); },
            releaseGemmaPrefillScratch() { events.push("release"); },
            gemmaMatvec: (tensor, inputs) => inputs.map(() => new Float32Array(tensor.rows)),
            gemmaAttention(queries, history) {
                // Fail after just one layer on retry, and after both layers in the error cases.
                if (Boolean(history.window) === (mode === "retry") && history.end > 96 &&
                    (queries.length > 32 || mode === "exhausted")) {
                    if (mode === "validation") throw new Error("validation");
                    if (mode === "cancel") control.abort();
                    throw new WebGpuMemoryError("allocation");
                }
                return queries;
            },
        }, model, {
            signal: control.signal, promptCache, messages: [{ role: "user", content: "x".repeat(139) }], maxTokens: 1,
            onProgress({ stage, layer, current }) { if (stage === "prefill" && !layer) events.push(current); },
        });
        if (mode === "retry") {
            await run;
            assert.deepEqual(promptCache.prefix.decoder.histories.map((h) => h.end), [165, 165]);
            assert.deepEqual(events, [[165, 96], 96, 165, "release", [165, 32], 128, 160, 165, "release"]);
        } else if (mode === "exhausted") {
            await assert.rejects(run, WebGpuMemoryError);
            assert.deepEqual(events, [[165, 96], 96, 165, "release", [165, 32], 128, "release"]);
        } else {
            await assert.rejects(run, mode === "cancel" ? { name: "AbortError" } : /validation/);
            assert.deepEqual(events, [[165, 96], 96, 165, "release"]);
        }
    }
});

test("generation releases prefill buffers before scoring and on cancellation", async () => {
    const { file, shape } = makeGemmaFixture(), model = await loadModel(file, shape);
    for (const abort of [false, true]) {
        const control = new AbortController(), events = [];
        const run = generateGemma({
            beginGemmaPrefill(total, rows) { events.push([total, rows]); },
            releaseGemmaPrefillScratch() { events.push("release"); },
            gemmaMatvec(tensor, inputs) {
                if (tensor === model.head.tensor("token_embd")) events.push("head");
                return inputs.map(() => new Float32Array(tensor.rows));
            },
            gemmaAttention: (queries) => queries,
        }, model, {
            signal: control.signal, messages: [{ role: "user", content: "hello ".repeat(24) }], maxTokens: 1,
            onProgress({ stage, current }) {
                if (abort && stage === "prefill" && current > 32) control.abort();
            },
        });
        if (abort) await assert.rejects(run, { name: "AbortError" });
        else await run;
        assert.deepEqual(events, [[73, 32], "release", ...(abort ? [] : ["head"])]);
    }
});

test("decode takes ownership of compatible rings and global pages only once", () => {
    const { device, make, buffers } = mockDevice();
    const retained = createGemmaPrefillKv(device, 524, 32, undefined, 600);
    const local = createGemmaHistory(1, 1, 11), global = createGemmaHistory(1, 1, 0);
    const skipped = createGemmaHistory(1, 1, 0);
    for (const history of [local, global, skipped]) {
        append(history, 510);
        const binding = bindGemmaPrefillKv(device, geometry(history, 13), make, retained);
        if (history.window) {
            // The restored prefix crosses physical slot zero before the new batch.
            for (let pos = 500; pos < 510; pos++) {
                const index = 2 * (pos % 24);
                assert.deepEqual([...binding.buffer.data.slice(index, index + 2)], [pos + 1, -pos - 1]);
            }
        }
        binding.commit();
        append(history, 14); // One unfused row after the last GPU commit.
    }
    const owned = new Set(), selected = retained.takeForDecode([local, global], 600, 512, owned);
    assert.deepEqual([...owned], buffers.slice(0, 2));
    assert.equal(selected.get(local).rows, 24);
    assert.equal(selected.get(global).rows, 600);
    assert.equal(selected.get(global).end, 523);
    assert.equal(retained.bytes, 0);
    assert.equal(retained.takeForDecode([local, global], 600, 512, owned).size, 0);
    retained.release();
    assert.deepEqual(buffers.map((b) => b.destroyed), [false, false, true]);
    for (const buffer of owned) buffer.destroy();
});

test("decode rejects stale, unrelated, incomplete or misaligned GPU histories", () => {
    for (const reason of ["different", "stale", "gap", "uncommitted", "alignment", "short page", "disabled"]) {
        const { device, make, buffers } = mockDevice();
        const history = createGemmaHistory(1, 1, 0), other = createGemmaHistory(1, 1, 0);
        if (reason === "alignment") device.limits.minStorageBufferOffsetAlignment = 8192;
        if (reason === "short page") device.limits.maxStorageBufferBindingSize = 100 * 8;
        const retained = createGemmaPrefillKv(device, 40, 40, undefined, reason === "disabled" ? 0 : 600);
        const batch = reason === "gap" || reason === "disabled" ? 32 : 40;
        const binding = bindGemmaPrefillKv(device, geometry(history, batch), make, retained);
        if (reason !== "uncommitted") binding.commit();
        append(history, reason === "stale" ? 39 : 40);
        append(other, 40);
        const owned = new Set(), selected = [reason === "different" ? other : history];
        assert.equal(retained.takeForDecode(selected, 600, 512, owned).size, 0, reason);
        assert.equal(owned.size, 0, reason);
        assert.ok(buffers[0].destroyed, reason);
    }
});

test("12B handoff keeps the planned decode capacity within the 1 GiB KV budget", () => {
    const prompt = 4096, batch = 32, MiB = 1024 ** 2;
    const { heads, sliding, widths, kvHeads, window } = gemmaShape;
    for (const [layers, total, expected, liveMiB] of [[16, 4224, 16, 256], [48, 4224, 48, 768], [48, 12288, 8, 128]]) {
        const { device } = mockDevice();
        // Test the production dimensions without allocating any payload.
        device.createBuffer = ({ size }) => ({ size, destroy() { this.destroyed = true; } });
        const retained = createGemmaPrefillKv(device, prompt, batch, undefined, total);
        const histories = sliding.slice(0, layers).map((local) => {
            const width = widths[+local], stride = width * kvHeads[+local] * 2;
            const history = { width, stride, window: local ? window : 0, end: 0 };
            assert.ok(retained.acquire(geometry(history, batch), 1));
            history.end = prompt;
            retained.commit(history, prompt);
            return history;
        });
        const { capacity, pageRows } = gemmaResidentKvPlan(histories, heads, device.limits, total);
        assert.equal(capacity, total);
        const owned = new Set(), selected = retained.takeForDecode(histories, capacity, pageRows, owned);
        assert.equal(selected.size, expected);
        // At full capacity there is no space for ring overlap. Only global pages carry over.
        let live = 0, planned = 0;
        for (const h of histories) {
            const size = (n) => 4 * h.stride * Math.min(n, h.window || n);
            if (selected.has(h)) live += size(prompt);
            planned += Math.max(size(capacity), selected.get(h)?.buffer.size ?? 0);
        }
        assert.equal(live, liveMiB * MiB);
        assert.ok(planned <= 1024 * MiB);
        for (const buffer of owned) buffer.destroy();
    }
});

test("single-batch handoff releases unclaimed KV on EOS, output failure or cancellation", async () => {
    const { file, shape } = makeGemmaFixture(), model = await loadModel(file, shape);
    for (const mode of ["eos", "error", "cancel"]) {
        const events = [], control = new AbortController();
        const run = generateGemma({
            beginGemmaPrefill(prompt, batch, { decodeTotal }) { events.push([prompt, batch, decodeTotal]); },
            releaseGemmaPrefillScratch(keep) { events.push(keep); },
            releaseGemmaHandoff() { events.push("release"); },
            gemmaResident() { assert.fail("Resident setup should not run"); },
            gemmaMatvec(tensor, inputs) {
                const rows = inputs.map(() => new Float32Array(tensor.rows));
                if (tensor === model.head.tensor("token_embd")) {
                    events.push("head");
                    if (mode === "error") throw new Error("output failure");
                    rows[0][1] = 10; // EOS
                }
                return rows;
            },
            gemmaAttention: (queries) => queries,
        }, model, {
            signal: control.signal, messages: [{ role: "user", content: "hello" }], maxTokens: 3,
            onPrefillEnd() { if (mode === "cancel") control.abort(); },
        });
        if (mode === "eos") assert.equal((await run).reason, "eos");
        else if (mode === "cancel") await assert.rejects(run, { name: "AbortError" });
        else await assert.rejects(run, /output failure/);
        assert.deepEqual(events, [[27, 32, 30], true, ...(mode === "cancel" ? [] : ["head"]), "release"]);
    }
});
