import assert from "node:assert/strict";
import { once } from "node:events";
import { createServer } from "node:http";
import { test } from "node:test";
import { sampleFlashToken } from "./flash-engine.js";
import { loadModel } from "./flash-weights.js";
import { createGemmaApi } from "./gemma4-api.mjs";
import { createGemmaHistory, gemmaAttentionBounds, gemmaKvBytes } from "./gemma4-attention.js";
import { gemmaBatchEnd, generateGemma } from "./gemma4-engine.js";
import { makeGemmaFixture } from "./gemma4-fixture.js";
import { gemmaFileKey } from "./gemma4-kv.js";
import { createGemmaDecoder, filterGemmaLogits, gemmaGreedyCandidate, gemmaGreedyToken } from "./gemma4-layer.js";
import { gemmaImageSize, loadGemmaMedia } from "./gemma4-media.js";
import { gemmaResidentKvPlan } from "./gemma4-resident.js";
import { createGemmaTokenizer } from "./gemma4-tokenizer.js";
import { gemmaModelId, gemmaShape, loadGemmaAssistant } from "./gemma4-weights.js";

test("Gemma binding requires the mixed-window schedule and matches the assistant vocabulary", async () => {
    const fixture = makeGemmaFixture(), bad = makeGemmaFixture({ badShape: true });
    const model = await loadModel(fixture.file, fixture.shape);
    assert.equal(model.tied, true);
    assert.deepEqual(model.layers.map((layer) => layer.tensor("attn_k").rows), [16, 16]);
    assert.throws(() => model.layers[1].tensor("attn_v"), /Missing/);
    await assert.rejects(loadModel(bad.file, bad.shape), /sliding_window_pattern/);
    await assert.rejects(loadGemmaAssistant(fixture.file, model, fixture.assistantShape), /assistant GGUF/);
    const other = { ...model, tokens: ["different", ...model.tokens.slice(1)] };
    await assert.rejects(loadGemmaAssistant(fixture.assistantFile, other, fixture.assistantShape), /tokenizer differs/);
    await assert.rejects(loadGemmaMedia(fixture.assistantFile, true, true, fixture.mediaShape), /media GGUF/);
});

test("Gemma text uses Unicode BPE and media spans extend only sliding attention", async () => {
    const fixture = makeGemmaFixture(), model = await loadModel(fixture.file, fixture.shape);
    const tokenizer = createGemmaTokenizer(model);
    const piece = (symbol) => model.tokens.indexOf(symbol);
    assert.deepEqual(tokenizer.encode("hello  😀\n\n"), [
        piece("hello"), piece("▁"), piece("▁"), 16 + 240, 16 + 159, 16 + 152, 16 + 128, piece("\n\n"),
    ]);
    const rows = Array.from({ length: 25 }, () => new Float32Array(model.shape.embedding));
    const { ids, embeddings, visionEnds } = tokenizer.chat([{ role: "user", content: "<|image|>" }], false,
        [{ kind: "image", rows }, { kind: "audio", rows: rows.slice(0, 2) }]);
    const [[first, end]] = visionEnds;
    assert.equal(end - first, 25);
    assert.equal(ids.slice(0, first).includes(piece("<|image|>")), false);
    assert.equal(embeddings.get(first), rows[0]);
    assert.equal(embeddings.size, 27);
    assert.equal(gemmaBatchEnd(first, ids.length, visionEnds), end);
    assert.deepEqual(gemmaAttentionBounds(first, 0, end), [0, first + 1]);
    assert.deepEqual(gemmaAttentionBounds(first, 8, end), [first - 7, first + 8]);
    assert.equal(gemmaBatchEnd(0, 100, new Map([[23, 29]])), 23);
    assert.deepEqual(gemmaImageSize(4500, 1, 48, 70), [70 * 48, 48]);
});

test("Gemma paged KV drops rejected rows and keeps the cross-page sliding window", () => {
    const history = createGemmaHistory(1, 1, 8);
    const append = (i, x = i) => history.append(i, Float32Array.of(x), Float32Array.of(-x));
    for (let i = 0; i < 128; i++) append(i);
    history.commit(128);
    append(128);
    append(129, 1e6);
    history.commit(129);
    append(129);
    assert.deepEqual([...history.range(126, 130)].flatMap(([, rows]) => [...rows]), [126, -126, 127, -127, 128, -128, 129, -129]);
    for (let i = 130; i < 140; i++) append(i);
    history.commit(140);
    assert.throws(() => [...history.range(0, 128)], /Missing Gemma KV page/);
});

test("Gemma enforces the generation limit without a streaming callback", async () => {
    const { file, shape } = makeGemmaFixture();
    const model = await loadModel(file, shape);
    const output = model.head.tensor("token_embd"), token = model.tokens.indexOf("!");
    let scores = 0;
    const result = await generateGemma({
        gemmaMatvec(tensor, rows) {
            return rows.map(() => {
                const row = new Float32Array(tensor.rows);
                if (tensor === output) row[++scores <= 2 ? token : model.specialIds[1]] = 1;
                return row;
            });
        },
        gemmaAttention: (queries) => queries,
    }, model, { messages: [{ role: "user", content: "hello" }], maxTokens: 2 });
    assert.equal(scores, 2);
    assert.equal(result.generated, 2);
    assert.equal(result.reason, "length");
});

test("Gemma widens text prefill only when the original context still fits the KV budget", async () => {
    const { file, shape } = makeGemmaFixture();
    const loaded = await loadModel(file, shape);
    const model = { ...loaded, shape: { ...shape, window: 48 } };
    const messages = [{ role: "user", content: "hello ".repeat(48) }];
    const promptTokens = createGemmaTokenizer(model).chat(messages, false).ids.length;
    const maxTokens = 320 - promptTokens;
    const shortBudget = gemmaKvBytes(model.shape, promptTokens + maxTokens, 32);
    const wideBudget = gemmaKvBytes(model.shape, promptTokens + maxTokens, 96);
    assert.ok(shortBudget < wideBudget);
    async function prefill(kvLimit) {
        const batches = [];
        const output = model.head.tensor("token_embd");
        const result = await generateGemma({
            gemmaPrefillRows: 96,
            gemmaMatvec(tensor, inputs) {
                return inputs.map(() => {
                    const row = new Float32Array(tensor.rows);
                    if (tensor === output) row[model.specialIds[1]] = 1;
                    return row;
                });
            },
            gemmaAttention: (queries) => queries,
        }, model, { messages, maxTokens, kvLimit, onProgress({ stage, layer, first, current }) {
            if (stage === "prefill" && layer === 0) batches.push(current - first + 1);
        } });
        assert.equal(result.promptTokens, promptTokens);
        assert.equal(result.reason, "eos");
        assert.equal(batches.reduce((sum, n) => sum + n, 0), promptTokens);
        return batches;
    }
    assert.equal(Math.max(...await prefill(shortBudget)), 32);
    assert.ok(Math.max(...await prefill(wideBudget)) > 32);
});

test("Gemma prefix rewind rejects evicted rows and respects the exact start of a restored page", () => {
    const local = createGemmaHistory(1, 1, 8);
    for (let pos = 0; pos < 140; pos++) local.append(pos, Float32Array.of(pos), Float32Array.of(-pos));
    local.commit(140);
    assert.equal(local.canRewind(135), false);
    assert.equal(local.canRewind(136), true);
    local.rewind(136);
    local.append(136, Float32Array.of(5), Float32Array.of(-5));
    assert.deepEqual([...local.range(135, 137)][0][1], Float32Array.of(135, -135, 5, -5));

    const restored = createGemmaHistory(1, 1, 8);
    restored.restore(129, new Float32Array(16), 137);
    assert.throws(() => restored.rewind(136), /evicted Gemma KV/);
    assert.equal(restored.canRewind(137), true);
    assert.throws(() => [...restored.range(128, 137)], /Missing Gemma KV page/);
});

test("Gemma protects only the prompt pages needed for rewind, even after decode leaves a gap", () => {
    const history = createGemmaHistory(1, 1, 8);
    const append = (i) => history.append(i, Float32Array.of(i), Float32Array.of(-i));
    for (let i = 0; i < 136; i++) append(i);
    assert.equal(history.rewindReserveBytes(135, 136, 140), 128 * 8);
    history.protectRewind(135, 136);
    history.commit(136);
    for (let i = 136; i < 400; i++) {
        append(i);
        history.commit(i + 1);
    }
    assert.equal(history.canRewind(135, false), false);
    assert.equal(history.canRewind(134), false);
    assert.equal(history.canRewind(137), false);
    assert.throws(() => [...history.range(127, 135)], /Missing Gemma KV page/);
    history.rewind(135);
    assert.deepEqual([...history.range(127, 135)].flatMap(([, rows]) => [...rows]),
        Array.from({ length: 8 }, (_, i) => [127 + i, -127 - i]).flat());
    append(135);
    assert.deepEqual([...history.range(134, 136)][0][1], Float32Array.of(134, -134, 135, -135));
});

test("Gemma restores an exact prompt prefix after a long reply only when the KV budget has headroom", async () => {
    const { file, shape } = makeGemmaFixture();
    const model = await loadModel(file, shape);
    const tokenizer = createGemmaTokenizer(model), output = model.head.tensor("token_embd");
    const initial = [{ role: "user", content: "hello" }];
    const followup = [...initial, { role: "assistant", content: "!".repeat(150) }, { role: "user", content: "hello again" }];
    const { ids, replyStart } = tokenizer.chat(initial, false);
    assert.ok(replyStart < ids.length && tokenizer.chat(followup, false).ids.slice(0, replyStart).every((id, i) => id === ids[i]));
    const token = model.tokens.indexOf("!");
    const kernels = {
        gemmaMatvec(tensor, rows) {
            return rows.map(() => {
                const out = new Float32Array(tensor.rows);
                if (tensor === output) out[token] = 1;
                return out;
            });
        },
        gemmaAttention: (queries) => queries,
    };
    const tightBudget = gemmaKvBytes(shape, ids.length + 150, 32);
    async function run(kvLimit) {
        const promptCache = {};
        const first = await generateGemma(kernels, model, { messages: initial, maxTokens: 150, kvLimit, promptCache, onToken() {} });
        assert.equal(first.generated, 150);
        const notes = [];
        const next = await generateGemma(kernels, model, { messages: followup, maxTokens: 1, promptCache, onToken() {},
            onCheckpoint: (note) => notes.push(note) });
        return { next, notes };
    }
    const retained = await run(tightBudget + 2 * 1024 ** 2);
    assert.equal(retained.next.reusedPromptTokens, replyStart);
    assert.match(retained.notes.join("\n"), /Restored protected sliding KV/);
    const bounded = await run(tightBudget);
    assert.equal(bounded.next.reusedPromptTokens, undefined);
    assert.equal(bounded.next.promptTokens, retained.next.promptTokens);
});

test("Gemma resident capacity budgets the full global history but only the live sliding rows", () => {
    const { widths, kvHeads, window, sliding, heads, context } = gemmaShape;
    const histories = sliding.map((local) => createGemmaHistory(widths[+local], kvHeads[+local], local ? window : 0));
    const limits = { maxBufferSize: 256 * 1024 ** 2, maxStorageBufferBindingSize: 128 * 1024 ** 2,
        minStorageBufferOffsetAlignment: 256 };
    const { capacity, pageRows } = gemmaResidentKvPlan(histories, heads, limits, context);
    const cost = (tokens) => histories.reduce((bytes, h) => bytes + 4 * h.stride * Math.min(tokens, h.window || tokens), 0);
    assert.ok(capacity >= 10_000);
    assert.ok(cost(capacity) <= 1024 ** 3 && cost(capacity + 1) > 1024 ** 3);
    assert.ok(pageRows < capacity);
    const small = gemmaResidentKvPlan(histories, heads, { ...limits, maxStorageBufferBindingSize: 4 * 1024 ** 2 }, context);
    assert.equal(small.capacity * 4 * histories[0].stride, 4 * 1024 ** 2);
});

test("Gemma greedy scoring accepts ID zero, stops on EOS and preserves output progress", async () => {
    const { file, shape } = makeGemmaFixture();
    const model = await loadModel(file, shape), output = model.head.tensor("token_embd");
    const emitted = [], stages = [], ids = [0, model.specialIds[1]];
    const kernels = {
        gemmaMatvec(tensor, rows) {
            assert.notEqual(tensor, output);
            return rows.map(() => new Float32Array(tensor.rows));
        },
        gemmaAttention: (queries) => queries,
        gemmaGreedyHead(tensor, row, owner) {
            assert.equal(tensor, output);
            assert.equal(row.length, shape.embedding);
            assert.equal(owner, model);
            return ids.shift();
        },
    };
    const options = { messages: [{ role: "user", content: "hello" }], maxTokens: 3, promptCache: {},
        onToken({ id }) { emitted.push(id); },
        onProgress({ stage, layer, layers }) { if (layer === layers) stages.push(stage); } };
    const result = await generateGemma(kernels, model, options);
    assert.deepEqual(emitted, [0]);
    assert.deepEqual(stages, ["prefill", "decode"]);
    assert.equal(result.reason, "eos");

    ids.push(model.specialIds[1]);
    const repeat = await generateGemma(kernels, model, options);
    assert.equal(repeat.reusedPromptTokens, result.promptTokens);
    assert.equal(repeat.generated, 0);
    assert.equal(repeat.reason, "eos");

    const controller = new AbortController();
    kernels.gemmaGreedyHead = () => { controller.abort(); return 0; };
    await assert.rejects(generateGemma(kernels, model, { ...options, signal: controller.signal }), { name: "AbortError" });
    assert.deepEqual(emitted, [0]);
});

test("Gemma keeps full prompt logits on request and full sampled rows at positive temperature", async () => {
    const { file, shape } = makeGemmaFixture();
    const model = await loadModel(file, shape), output = model.head.tensor("token_embd");
    const token = model.tokens.indexOf("!"), [suppressed] = model.suppressed;
    const calls = [];
    let draws = 0, captured;
    const kernels = {
        gemmaMatvec(tensor, rows) {
            if (tensor !== output) return rows.map(() => new Float32Array(tensor.rows));
            calls.push("full");
            const row = new Float32Array(tensor.rows);
            row[suppressed] = 100;
            row[token] = 30;
            return [row];
        },
        gemmaGreedyHead() { calls.push("greedy"); return token; },
        gemmaAttention: (queries) => queries,
    };
    const options = { messages: [{ role: "user", content: "hello" }], maxTokens: 2,
        random() { draws++; return 0.4; }, onToken({ id }) { assert.equal(id, token); } };
    await generateGemma(kernels, model, { ...options, onPromptLogits(row) { captured = row; } });
    assert.equal(captured.length, shape.vocab);
    assert.equal(captured[suppressed], -Infinity);
    assert.equal(captured[token], Math.fround(30 * Math.tanh(1)));
    assert.deepEqual(calls, ["full", "greedy"]);
    assert.equal(draws, 0);
    calls.length = 0;
    await generateGemma(kernels, model, { ...options, temperature: 0.7 });
    assert.deepEqual(calls, ["full", "full"]);
    assert.equal(draws, 2);
});

test("Gemma greedy scoring uses a separate output matrix when supplied", async () => {
    const { file, shape } = makeGemmaFixture();
    const model = await loadModel(file, shape);
    const decoder = createGemmaDecoder({ gemmaGreedyHead: (tensor) => tensor }, {
        ...model, tied: false, head: { tensor: (name) => name },
    });
    assert.equal(await decoder.greedy(new Float32Array(shape.embedding)), "output");
});

test("Gemma greedy scoring preserves the full softcap ordering, suppression and rounded ties", () => {
    for (const [raw, suppressed, softcap, expected] of [
        [[-8, 1, 2], [], 30, 2],
        [[9, 2, 2], [0], 30, 1],
        [[4, 1], [0, 0], 0, 1],
        [[500, 1000, 4000], [], 30, 0],
        [[-1000, -500, -400], [], 30, 0],
        [[2, 3], [], 0, 1],
    ]) {
        const row = Float32Array.from(raw), model = { shape: { softcap }, suppressed };
        assert.equal(gemmaGreedyToken(row, model), expected);
        assert.equal(gemmaGreedyToken(row, model), sampleFlashToken(filterGemmaLogits(row.slice(), model), 0));
    }
    assert.throws(() => gemmaGreedyToken(Float32Array.of(5), { shape: { softcap: 30 }, suppressed: [0] }), /No finite output logits/);
    assert.throws(() => gemmaGreedyToken(Float32Array.of(5, NaN), { shape: { softcap: 30 }, suppressed: [1] }), /Nonfinite Gemma/);
});

test("compact Gemma greedy results fall back for rounded ties and report invalid scores", () => {
    function tiles(...records) {
        const values = new Float32Array(records.length * 4), bits = new Uint32Array(values.buffer);
        records.forEach(([best, second, id, invalid = 0], i) => {
            values.set([best, second], i * 4);
            bits.set([id, invalid], i * 4 + 2);
        });
        return values;
    }
    assert.equal(gemmaGreedyCandidate(tiles([5, 1, 25], [6, 3, 1100]), 30), 1100);
    assert.equal(gemmaGreedyCandidate(tiles([6, 1, 25], [6, 3, 1100]), 0), 25);
    assert.equal(gemmaGreedyCandidate(tiles([500, 300, 25], [600, 3, 1100]), 30), null);
    const low = -3.402823466e38;
    assert.equal(gemmaGreedyCandidate(tiles([10, low, 25], [low, low, 0xffffffff]), 30), 25);
    assert.equal(gemmaGreedyCandidate(tiles([low, low, 25], [low, low, 0xffffffff]), 0), 25);
    assert.throws(() => gemmaGreedyCandidate(tiles([6, 3, 1100, 1]), 30), /Nonfinite Gemma/);
});

test("Gemma abandons a rejected greedy pair and restarts from unchanged host KV", async () => {
    const { file, shape } = makeGemmaFixture();
    const model = await loadModel(file, shape), output = model.head.tensor("token_embd");
    const token = model.tokens.indexOf("!"), eos = model.specialIds[1];
    let attempts = 0, destroyed = 0, pairs = 0;
    const steps = [], emitted = [];
    const result = await generateGemma({
        gemmaMatvec(tensor, rows) {
            return rows.map(() => {
                const out = new Float32Array(tensor.rows);
                if (tensor === output) out[token] = 1;
                return out;
            });
        },
        gemmaAttention: (queries) => queries,
        gemmaResident(_model, histories) {
            attempts++;
            return {
                capacity: model.context,
                preferGreedyPairs: true,
                destroy() { destroyed++; },
                stepPair() { pairs++; return { retry: true }; },
                step(_id, position) {
                    for (const history of histories) {
                        assert.equal(history.end, position);
                        const row = new Float32Array(history.stride / 2);
                        history.append(position, row, row);
                    }
                    steps.push(position);
                    return steps.length === 1 ? token : eos;
                },
            };
        },
    }, model, { messages: [{ role: "user", content: "hello" }], maxTokens: 6, onToken: ({ id }) => emitted.push(id) });
    assert.deepEqual(emitted, [token, token]);
    assert.deepEqual(steps, [result.promptTokens, result.promptTokens + 1]);
    assert.equal(result.reason, "eos");
    assert.equal(pairs, 1);
    assert.equal(attempts, 2);
    assert.equal(destroyed, 2);
});

test("Gemma continues a long-budget reply with paged decode when resident KV fills", async () => {
    const { file, shape } = makeGemmaFixture();
    const model = { ...await loadModel(file, shape), context: 16_384 };
    const output = model.head.tensor("token_embd"), token = model.tokens.indexOf("!");
    const emitted = [], residentPositions = [], switches = [];
    let logitsCalls = 0, destroyed = 0;
    const result = await generateGemma({
        gemmaMatvec(tensor, rows) {
            if (tensor !== output) return rows.map(() => new Float32Array(tensor.rows));
            const id = logitsCalls++ < 2 ? token : model.specialIds[1];
            return rows.map(() => Float32Array.from({ length: tensor.rows }, (_, i) => +(i === id)));
        },
        gemmaAttention: (queries) => queries,
        gemmaResident(_model, histories) {
            const capacity = histories[0].end + 2;
            return {
                capacity,
                destroy() { destroyed++; },
                step(_id, position) {
                    assert.ok(position < capacity);
                    residentPositions.push(position);
                    for (const history of histories) {
                        const row = new Float32Array(history.stride / 2);
                        history.append(position, row, row);
                    }
                    return token;
                },
            };
        },
    }, model, {
        messages: [{ role: "user", content: "hello" }], maxTokens: 10_000,
        onToken: ({ id }) => emitted.push(id),
        onOptimization: (note) => switches.push(note),
    });
    assert.deepEqual(residentPositions, [result.promptTokens, result.promptTokens + 1]);
    assert.deepEqual(emitted, [token, token, token, token]);
    assert.equal(result.reason, "eos");
    assert.equal(destroyed, 1);
    assert.match(switches.join("\n"), /resident KV limit.*paged decode/);
});

test("Gemma starts independent layer parameter reads while QKV is pending", { timeout: 2000 }, async () => {
    const { file, shape } = makeGemmaFixture(), model = await loadModel(file, shape);
    const started = Promise.withResolvers(), finish = Promise.withResolvers(), reads = [];
    const matvec = (tensor, rows) => rows.map(() => new Float32Array(tensor.rows));
    const decoder = createGemmaDecoder({
        gemmaMatvec: matvec,
        async gemmaQkv(tensors, rows) {
            started.resolve();
            await finish.promise;
            return tensors.map((tensor) => matvec(tensor, rows));
        },
        gemmaAttention: (q) => q,
    }, model);
    const layer = model.layers[0], observed = { ...layer, vector(name) {
        reads.push(name);
        return layer.vector(name);
    } };
    const step = decoder.block(observed, [new Float32Array(shape.embedding)], 0, [0]);
    await started.promise;
    const earlyReads = [...reads];
    finish.resolve();
    await step;
    assert.ok(["attn_k_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm", "layer_output_scale"]
        .every((name) => earlyReads.includes(name)), `Reads before QKV completion: ${earlyReads.join(", ")}`);
});

test("Gemma disk-cache identity checks model contents beyond the first hash chunk", async () => {
    const prefix = new Uint8Array(16 * 1024 ** 2), bytes = new Blob([prefix, Uint8Array.of(5)]);
    const digest = await gemmaFileKey([bytes]);
    assert.deepEqual(digest, await gemmaFileKey([bytes]));
    assert.notDeepEqual(digest, await gemmaFileKey([new Blob([prefix, Uint8Array.of(6)])]));
    await assert.rejects(gemmaFileKey([bytes], AbortSignal.abort()), { name: "AbortError" });
});

test("authenticated loopback text requests go to one browser and return JSON or streaming tokens", async (t) => {
    const api = createGemmaApi("test-only");
    const server = createServer((req, res) => { void api.handle(req.url, req, res); });
    server.listen(0, "127.0.0.1");
    await once(server, "listening");
    t.after(() => {
        api.close();
        server.close();
        server.closeAllConnections();
    });
    const origin = `http://127.0.0.1:${server.address().port}`, tab = "20000000-2000-2000-2000-200000000000";
    const auth = "Bearer test-only";
    const send = (route, body, headers = {}) => fetch(origin + route, { method: "POST",
        headers: { "Content-Type": "application/json", Authorization: auth, ...headers }, body: JSON.stringify(body),
        signal: AbortSignal.timeout(5000) });
    const poll = (extra = {}) => send("/gemma-worker/poll", { tab, ready: true, ...extra }, { Origin: origin });
    const prompt = { model: gemmaModelId, messages: [{ role: "user", content: "Hello" }], max_tokens: 2 };
    const request = (extra = {}) => send("/v1/chat/completions", { ...prompt, ...extra });
    assert.equal((await fetch(origin + "/v1/models")).status, 401);
    assert.equal((await send("/gemma-worker/poll", { tab, ready: true }, { Origin: "https://example.com" })).status, 403);
    assert.equal((await request()).status, 503);
    assert.equal((await poll()).status, 200);
    assert.equal((await poll({ tab: "30000000-3000-3000-3000-300000000000" })).status, 409);
    assert.equal((await request({ tools: [] })).status, 400);

    async function takeJob() {
        for (let i = 0; i < 40; i++) {
            const assignment = await (await poll()).json();
            if (assignment.job) return assignment;
            await new Promise((resolve) => setTimeout(resolve, 20));
        }
        assert.fail("No job reached the browser.");
    }
    for (const stream of [false, true]) {
        const sent = request({ stream });
        const { job, options } = await takeJob();
        assert.equal(options.maxTokens, 2);
        assert.equal(options.messages[0].content, "Hello");
        assert.equal((await request()).status, 429);
        await poll({ job, text: "Hi" });
        await poll({ job, text: "!", result: { promptTokens: 12, generated: 2, reason: "length" } });
        const response = await sent;
        assert.equal(response.status, 200);
        if (stream) {
            const raw = await response.text();
            assert.match(raw, /"content":"Hi"[\s\S]+"content":"!"[\s\S]+"finish_reason":"length"[\s\S]+data: \[DONE\]/);
        } else {
            const completion = await response.json();
            assert.equal(completion.choices[0].message.content, "Hi!");
            assert.equal(completion.usage.total_tokens, 14);
        }
    }
});
