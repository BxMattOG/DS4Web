import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { test } from "node:test";
import { generateFlash } from "./flash-engine.js";
import { makeQwenFixture, makeQwenVisionFixture } from "./flash-fixture.js";
import { loadModel } from "./flash-weights.js";
import { BF16, F16, IQ2_XXS, Q2_K, Q4_K, Q8_0 } from "./flash-kernels.js";
import { createQwenHash, createQwenPositions, qwenConv, qwenSelectedRows, rotateQwen } from "./qwen-layer.js";
import { createQwenTokenizer, qwenPieces } from "./qwen-tokenizer.js";
import { loadQwenVision, qwenVisionPatches } from "./qwen-vision.js";

test("Qwen binds packed projection views and preserves logical vs padded expert widths", async () => {
    const next = makeQwenFixture(true), small = makeQwenFixture(false);
    const [ flash, a3b ] = await Promise.all([loadModel(next.file, next.shape), loadModel(small.file, small.shape)]);
    const expert = flash.layers[0].tensor("ffn_down_exps");
    assert.equal(flash.layers[0].tensor("ffn_gate_exps").type, IQ2_XXS);
    assert.equal(expert.type, Q2_K);
    assert.equal(expert.columns, 256);
    assert.equal(flash.layers[0].tensor("ffn_down_shexp").columns, 160);
    const layer = a3b.layers[0], packed = layer.tensor("attn_qkv_gate"), qkv = layer.tensor("attn_qkv");
    assert.equal(layer.tensor("ffn_down_exps").type, Q4_K);
    assert.deepEqual(await layer.tensor("attn_gate").readRows(0, 1), await packed.readRows(qkv.rows, 1));
    assert.throws(() => layer.tensor("attn_gate").readRows(-1, 1), /Invalid packed Qwen row range/);
});

test("Qwen n-gram lookup wraps 64-bit products and resets history at EOS", () => {
    const hash = createQwenHash({ ngram: 3, ngramHeads: 2, pleEos: 100, hash: {
        multipliers: [0xfffffffffffffff5n, 0x20000000000005n, 17n],
        offsets: [0n, 5n, 12n, 19n], widths: [5n, 7n, 7n, 9n],
    } });
    // Values computed with the original qwen4_ple_step from ds4.c.
    assert.deepEqual([37, 60, 100, 17, 18, 91].map((id) => [...hash(id)]),
        [[2, 5, 14, 23], [2, 11, 15, 24], [2, 7, 14, 21], [1, 7, 16, 19], [2, 11, 16, 26], [3, 10, 17, 23]]);
});

test("Qwen reads a BF16 n-gram row without materializing the entire table", async () => {
    const { file, shape } = makeQwenFixture(true);
    const reads = [];
    const model = await loadModel({ size: file.size, slice(start, end) {
        reads.push(end - start);
        return file.slice(start, end);
    } }, shape);
    const oldReads = reads.length;
    const tensor = model.head.tensor("ngrams");
    const row = await model.head.vector("ngrams", 19);
    assert.equal(tensor.type, BF16);
    assert.equal(row.length, 64);
    assert.deepEqual(reads.slice(oldReads), [128]);
});

test("QSA expands selected complete blocks in input order plus the incomplete tail", () => {
    assert.deepEqual(qwenSelectedRows([], 7, 4), [0, 1, 2, 3, 4, 5, 6]);
    assert.deepEqual(qwenSelectedRows([2, 1, 6], 14, 8), [0, 1, 2, 3, 8, 9, 10, 11, 12, 13]);
});

test("Qwen causal PLE convolution retains the correctly dilated row", () => {
    const history = [Float32Array.of(0), Float32Array.of(0), Float32Array.of(0)];
    const weights = Float32Array.of(1, 0);
    const result = [2, 3, 4, 5].map((value) => qwenConv(Float32Array.of(value), weights, history, 2, 3)[0]);
    assert.deepEqual(result.slice(0, 3), [0, 0, 0]);
    assert.ok(Math.abs(result[3] - 2 / (1 + Math.exp(-2))) < 1e-6);
});

test("Qwen ChatML uses checkpoint-specific no-think formatting and stop markers", async () => {
    for (const is38 of [true, false]) {
        const { file, shape } = makeQwenFixture(is38);
        const model = await loadModel(file, shape), tokenizer = createQwenTokenizer(model);
        const tokens = tokenizer.chat([{ role: "user", content: "hi" }]);
        const rendered = new TextDecoder().decode(Uint8Array.from(tokens.flatMap((id) => [...tokenizer.bytes(id)])));
        const prefix = is38 ? "" : "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n";
        const suffix = is38 ? "<think>\n\n</think>\n\n" : "<think></think>";
        assert.equal(rendered, prefix + "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n" + suffix);
        assert.ok(tokenizer.stop(model.tokens.indexOf("<|im_end|>")));
        assert.ok(tokenizer.stop(model.tokens.indexOf("<|endoftext|>")));
    }
    assert.deepEqual([...qwenPieces("N\u00f3i123")], ["N\u00f3i", "1", "2", "3"]);
});

test("Qwen vision binds the n-gram GGUF tail and Q8_0 sidecar without reading language weights", async () => {
    const embedded = makeQwenVisionFixture(false), next = makeQwenVisionFixture(true);
    const tail = embedded.file.size - embedded.encoder.size;
    const guarded = { size: embedded.file.size, slice(start, end) {
        assert.ok(end <= 64 * 1024 || start >= tail, `Unexpected language weight read ${start}-${end}`);
        return embedded.file.slice(start, end);
    } };
    const [a3b, sidecar] = await Promise.all([
        loadQwenVision(guarded, embedded.shape, undefined, embedded.visionShape),
        loadQwenVision(null, next.shape, next.visionFile, next.visionShape),
    ]);
    assert.equal(a3b.side, 3);
    const patch = a3b.stem.tensor("patch0");
    assert.deepEqual([patch.type, patch.columns, patch.rows], [BF16, 768, 32]);
    assert.equal((await patch.readRows(31, 1)).byteLength, 1536);
    assert.equal(sidecar.layers[0].tensor("qkv").type, Q8_0);
    assert.equal(sidecar.layers[0].tensor("down").type, F16);
    await assert.rejects(loadQwenVision(next.file, next.shape), /separate Qwen3\.8/);
    await assert.rejects(loadQwenVision(embedded.file.slice(0, tail), embedded.shape), /no built-in vision encoder/);
    await assert.rejects(loadQwenVision(null, { ...next.shape, embedding: 512 }, next.visionFile, next.visionShape),
        /projection width/);
});

test("Qwen packs RGB channels in native 2x2 merge-window order", () => {
    const width = 64, height = 32, patch = 16;
    const rgba = Uint8ClampedArray.from({ length: width * height * 4 }, (_, i) => {
        const pixel = i >> 2, tile = 4 * Math.floor(pixel / width / patch) + Math.floor((pixel % width) / patch);
        return [tile * 32, 0, 255, 255][i % 4];
    });
    const { patches, cols, rows } = qwenVisionPatches({ width, height, rgba }, patch, { minTokens: 1, maxTokens: 2 });
    const plane = patch * patch;
    assert.deepEqual([cols, rows, patches.length], [4, 2, 24 * plane]);
    const red = [0, 1, 4, 5, 2, 3, 6, 7].map((tile) => Math.fround((Math.fround(tile * 32 / 255) - 0.5) * 2));
    for (const [i, expected] of red.entries()) {
        assert.deepEqual([patches[i * 3 * plane], patches[i * 3 * plane + plane], patches[i * 3 * plane + 2 * plane]],
            [expected, -1, 1]);
    }
});

test("Qwen bicubic resize and normalized patches match DS4's scalar preprocessor", () => {
    const { image, budget } = makeQwenVisionFixture(false);
    const { patches, cols, rows } = qwenVisionPatches(image, 16, budget);
    assert.deepEqual([cols, rows], [8, 4]);
    const le = Buffer.allocUnsafe(patches.length * 4);
    for (const [i, value] of patches.entries()) le.writeFloatLE(value, i * 4);
    assert.equal(createHash("sha256").update(le).digest("hex"), "0bddb12b0c8f2382af207000093e936c332ea9610bd5fb1e23591431641442c9");
});

test("Qwen ChatML replaces only image pads and uses three RoPE axes across multiple images", async () => {
    const { file, shape } = makeQwenFixture(true);
    const model = await loadModel(file, shape), tokenizer = createQwenTokenizer(model);
    const data = (n) => Float32Array.from({ length: n * shape.embedding }, (_, i) => 1 + Math.floor(i / shape.embedding));
    const images = [{ cols: 4, rows: 2, data: data(8) }, { cols: 2, rows: 2, data: data(4) }];
    const messages = [{ role: "user", content: "a" }], imageRows = new Map(), imageSpans = [];
    const tokens = tokenizer.chat(messages, false, 75, { images, imageRows, imageSpans });
    assert.deepEqual(imageSpans, [{ start: 4, cols: 4, rows: 2 }, { start: 14, cols: 2, rows: 2 }]);
    for (const { start, cols, rows } of imageSpans) {
        const end = start + cols * rows;
        assert.equal(model.tokens[tokens[start - 1]], "<|vision_start|>");
        assert.equal(model.tokens[tokens[end]], "<|vision_end|>");
        for (let i = start; i < end; i++) {
            assert.equal(model.tokens[tokens[i]], "<|image_pad|>");
            assert.equal(imageRows.get(i)[0], i - start + 1);
        }
    }
    assert.equal(model.tokens[tokens[19]], "a");
    const at = createQwenPositions(imageSpans);
    // Match qwen4_mrope_pos in ds4.c for both spans and subsequent text/decode.
    assert.deepEqual([3, 4, 5, 8, 11, 12, 14, 17, 18, tokens.length].map(at),
        [3, [4, 4, 4], [4, 4, 5], [4, 5, 4], [4, 5, 7], 8, [10, 10, 10], [10, 11, 11], 12, tokens.length - 6]);
    const x = Float32Array.of(1, 1, 1, 1, 0, 0, 0, 0, 9);
    const angles = [4, 5 / 2, 7 / 4, 4 / 8];
    assert.deepEqual([...rotateQwen(x, 9, Float32Array.of(1, 0.5, 0.25, 0.125), at(11))],
        [...angles.map((a) => Math.fround(Math.cos(a))), ...angles.map((a) => Math.fround(Math.sin(a))), 9]);
    await assert.rejects(generateFlash(null, { ...model, context: tokens.length }, { messages, images, maxTokens: 1 }),
        /exceeds the .* context/);
});
