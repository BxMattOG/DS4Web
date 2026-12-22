import assert from "node:assert/strict";
import { test } from "node:test";
import { generateFlash, sampleFlashToken } from "./flash-engine.js";
import { makeGenerationFixture } from "./flash-fixture.js";
import { MXFP4, Q4_K } from "./flash-kernels.js";
import { createFlashLayerState, decodeFlashBlock, embeddingStreams, indexerQat } from "./flash-layer.js";
import { byteSymbols, createFlashTokenizer, flashSpecials, joyaiPieces } from "./flash-tokenizer.js";
import { loadDeepSeekV4, loadFlashQ2 } from "./flash-weights.js";

test("JoyAI preserves code whitespace, newlines on punctuation, and three-digit runs", () => {
    const text = "    int>;\n 12345 \u00e8 \u4e16\u754c";
    assert.deepEqual([...joyaiPieces(text)], ["   ", " int", ">;\n", " ", "123", "45", " \u00e8", " \u4e16\u754c"]);
});

test("BPE uses the best merge rank, keeps leftmost ties, and preserves UTF-8 token bytes", () => {
    const tokens = [...byteSymbols, ...Object.values(flashSpecials), "ab", "bc", "abc", "aa"];
    const tokenizer = createFlashTokenizer(tokens, ["b c", "a b", "a bc", "a a"]);
    assert.deepEqual(tokenizer.encode("abc"), [tokens.indexOf("abc")]);
    assert.deepEqual(tokenizer.encode("aaa"), [tokens.indexOf("aa"), 97]);
    const emoji = "\u{1f680}";
    const decoder = new TextDecoder();
    const fragments = tokenizer.encode(emoji).map((id) => decoder.decode(tokenizer.bytes(id), { stream: true }));
    assert.deepEqual(fragments, ["", "", "", emoji]);
    assert.deepEqual(tokenizer.chat([{ role: "system", content: "a" }, { role: "user", content: "b" }], true),
        [tokens.indexOf(flashSpecials.bos), 97, tokens.indexOf(flashSpecials.user), 98,
            tokens.indexOf(flashSpecials.assistant), tokens.indexOf(flashSpecials.think)]);
});

test("sampling keeps the lower ID for a greedy tie and excludes the low-probability tail", () => {
    const logits = new Float32Array([1, 2, 2, -10]);
    assert.equal(sampleFlashToken(logits, 0), 1);
    assert.equal(sampleFlashToken(logits, 1, { minP: 0.5, random: () => 0.99 }), 2);
    assert.equal(sampleFlashToken(logits, 1, { topP: 0.1, minP: 0, random: () => 0.99 }), 1);
});

test("full GGUF metadata sets the context and generation rejects overflow and aborts before GPU work", async () => {
    const { file, shape } = makeGenerationFixture();
    const model = await loadFlashQ2(file, shape);
    const messages = [{ role: "user", content: "aaa" }];
    const calls = { matvec() { assert.fail("Generation should not dispatch."); } };
    await assert.rejects(generateFlash(calls, model, { messages, maxTokens: 122 }), /7 tokens.*128-token context/);
    const controller = new AbortController();
    controller.abort();
    await assert.rejects(generateFlash(calls, model, { messages, maxTokens: 1, signal: controller.signal }),
        { name: "AbortError" });
});

test("ratio-4 compression overlaps its previous window and masks an unselected compressed row", async () => {
    const { file, shape } = makeGenerationFixture();
    const model = await loadFlashQ2(file, shape);
    const weight = model.layers[2];
    const weights = { ...weight, vector(name, row) {
        if (name === "attn_compressor_ape") return new Float32Array(shape.width * 2);
        if (name === "attn_compressor_norm") return new Float32Array(shape.width).fill(1);
        return weight.vector(name, row);
    } };
    const state = createFlashLayerState();
    const input = embeddingStreams(new Float32Array(shape.embedding).fill(1));
    let maskedHead;
    let scoreCalls = 0;
    const kernels = {
        matvec(tensor, _input, _start, count = tensor.rows) {
            const result = new Float32Array(count);
            if (tensor === weight.tensor("attn_compressor_kv")) result[0] = result[shape.width + 1] = 1;
            return result;
        },
        attention(q, history) {
            if (state.position === 7) maskedHead = history.slice(-shape.width);
            return new Float32Array(q.length);
        },
        indexScores(_q, keys) {
            assert.equal(keys.length, 2);
            scoreCalls++;
            return Float32Array.of(0, 1);
        },
    };
    for (let pos = 0; pos < 8; pos++) {
        const { selected } = await decodeFlashBlock(kernels, weights, state, input, shape, 2, 2);
        assert.deepEqual(selected.map(({ id }) => id), [2, 0]);
    }
    assert.equal(scoreCalls, 1);
    assert.equal(state.compressed[0][0], 0);
    assert.ok(state.compressed[0][1] > 0);
    assert.ok(state.compressed[1][0] > 0 && state.compressed[1][1] > 0);
    assert.deepEqual(maskedHead, state.compressed[1]);
});

test("indexer Hadamard and E2M1 quantization preserve only DC for a constant head", () => {
    const q = new Float32Array(128).fill(1);
    indexerQat(q);
    assert.equal(q[0], 12);
    assert.ok(q.subarray(1).every((v) => v === 0));
});

test("V4 selects the routed kernel per layer for mixed Q2/Q4_K and MXFP4 weights", async () => {
    const mixed = makeGenerationFixture(4, { quantization: "mixed" });
    const flash = await loadDeepSeekV4(mixed.file, mixed.shape);
    assert.equal(flash.quantization, "Q2 + Q4_K");
    assert.equal(flash.layers[3].tensor("ffn_down_exps").type, Q4_K);
    await assert.rejects(loadFlashQ2(mixed.file, mixed.shape), /Q2 checkpoint/);

    const mxfp4 = makeGenerationFixture(4, { quantization: "MXFP4" });
    const model = await loadDeepSeekV4(mxfp4.file, mxfp4.shape);
    assert.equal(model.layers[2].tensor("ffn_gate_exps").type, MXFP4);
    assert.equal(model.quantization, "MXFP4");
});

test("V4 Pro accepts split files in either order and rejects absent or duplicate tensors", async () => {
    const { files, shape } = makeGenerationFixture(4, { variant: "pro", quantization: "Q4_K", splitAt: 2 });
    const model = await loadDeepSeekV4([...files].reverse(), shape);
    assert.equal(model.name, "DeepSeek V4 Pro");
    assert.equal(model.quantization, "Q4_K");
    assert.equal((await model.head.vector("token_embd", 0))[0], 1);
    assert.equal(model.head.tensor("output").rows, shape.vocab);
    await assert.rejects(loadDeepSeekV4(files[0], shape), /tensor .* not found/);
    await assert.rejects(loadDeepSeekV4([files[0], files[0], files[1]], shape), /appears in multiple selected files/);
    const incompatible = makeGenerationFixture(5, { quantization: "Q4_K" });
    await assert.rejects(loadDeepSeekV4([files[0], incompatible.file], shape),
        /files disagree on deepseek4\.block_count/);
});

test("Pro's first hash-routed block emits compressed KV and normalizes expert weights to 2.5", async () => {
    const { file, shape } = makeGenerationFixture(4, { variant: "pro" });
    const { layers } = await loadDeepSeekV4(file, shape);
    const state = createFlashLayerState();
    state.position = 127;
    const row = new Float32Array(shape.width).fill(0.5);
    state.raw = Array.from({ length: 127 }, () => row);
    state.pendingKV = state.raw.slice();
    state.pendingScores = state.raw.slice();
    const kernels = {
        matvec: (tensor, _input, _start, count = tensor.rows) => new Float32Array(count),
        attention(q, history) {
            assert.equal(history.length, 129 * shape.width);
            return new Float32Array(q.length);
        },
    };
    const input = embeddingStreams(new Float32Array(shape.embedding));
    const { selected } = await decodeFlashBlock(kernels, layers[0], state, input, shape, 0, 2);
    assert.deepEqual(selected, [{ id: 2, weight: 1.25 }, { id: 0, weight: 1.25 }]);
    assert.equal(state.compressed.length, 1);
});
