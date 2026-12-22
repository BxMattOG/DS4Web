import assert from "node:assert/strict";
import { test } from "node:test";
import { createEngramLookup, engramRowBytes, readEngramRows } from "./deepseek41-engram.js";
import { v41CandidateBlocks, v41EngramGate, v41PoolPair, v41Quantize, v41Rope } from "./deepseek41-layer.js";
import { makeGenerationFixture } from "./flash-fixture.js";
import { byteSymbols, createFlashTokenizer, flashSpecials, v41System } from "./flash-tokenizer.js";
import { loadDeepSeek } from "./flash-weights.js";

test("V4.1 loads the GGUF layout and matches native Engram hashes across successive tokens", async () => {
    const { file, shape } = makeGenerationFixture(6, { variant: "v41" });
    const model = await loadDeepSeek(file, shape);
    assert.equal(model.name, "DeepSeek V4.1 Flash");
    assert.throws(() => model.layers[3].tensor("attn_compressor_kv"), /Missing/);
    assert.throws(() => model.layers[4].tensor("attn_compressor_gate"), /Missing/);
    assert.ok(model.engram.tables[0].factors[0] > BigInt(Number.MAX_SAFE_INTEGER));
    const lookup = createEngramLookup(model.engram);
    const ids = [256, 258, 97, 259].flatMap((token) =>
        lookup(token).map((row) => [row[0], row[8], row[23]]));
    // ds4_engram_hash() with the fixture's UINT64 multipliers and token sequence.
    assert.deepEqual(ids, [
        [1, 57, 162], [8, 96, 261], [5, 61, 166], [4, 92, 257],
        [6, 61, 166], [3, 90, 255], [2, 59, 165], [0, 89, 255],
    ]);
});

test("V4.1 Q4 accepts the two raw files even when a tensor row straddles them", async () => {
    const { file, shape } = makeGenerationFixture(6, { variant: "v41", quantization: "Q4_K" });
    let firstRead;
    const baseline = await loadDeepSeek({
        size: file.size,
        slice(start, end) {
            firstRead = start;
            return file.slice(start, end);
        },
    }, shape);
    const original = await baseline.head.vector("token_embd", 0);
    const split = firstRead + 3;
    const stem = "DeepSeek-V4.1-Flash-Q4.gguf";
    const first = new File([file.slice(0, split)], `${stem}.part1`);
    const last = new File([file.slice(split)], `${stem}.part2`);
    const model = await loadDeepSeek([last, first], shape);
    assert.equal(model.quantization, "Q4_K");
    assert.deepEqual(await model.head.vector("token_embd", 0), original);
    await assert.rejects(loadDeepSeek([last], shape), /both original V4.1 Q4 parts/);
});

test("Engram reads only the hashed rows and decodes their per-block FP8 scales", async () => {
    const row = new Uint8Array(engramRowBytes);
    row.set([0xb8, 0x01, 0x7e]);
    row[32] = 0x40;
    row.fill(127, 256);
    row[257] = 130;
    const reads = [];
    const table = { readRows: (i, count) => { reads.push([i, count]); return row; } };
    const result = await readEngramRows(table, [300000001, 7]);
    assert.deepEqual(reads, [[300000001, 1], [7, 1]]);
    assert.deepEqual([...result.slice(0, 4)], [-1, 2 ** -9, 448, 0]);
    assert.equal(result[256 + 32], 16);
    row[0] = 0x7f;
    await assert.rejects(readEngramRows(table, [0]), /Invalid V4.1 Engram FP8 code/);
});

test("V4.1 BF16 pair pooling, Engram gating, and KV formats preserve the expected rounding", () => {
    assert.deepEqual([...v41PoolPair(Float32Array.of(2, 4), [1000, -1000], Float32Array.of(6, 8), [-1000, 1000])],
        [2, 8]);
    const gated = v41EngramGate(Float32Array.of(1, 1, 1, 1), Float32Array.of(1, 1, 1, 1, 1),
        [1, -1, 1, -1], [1, 1, 1, 1], 1);
    assert.deepEqual([...gated], [1.734375, 1.265625, 1.734375, 1.265625]);
    const tensor = new Float32Array(128);
    tensor[64] = 1;
    v41Rope(tensor, 128, 1, true);
    assert.deepEqual([...tensor.slice(64, 66)], [0.5390625, 0.83984375]);
    const raw = v41Quantize(tensor.slice(), "raw");
    const latent = v41Quantize(tensor, "latent");
    assert.deepEqual([...raw.slice(64, 66)], [0.5625, 0.8125]);
    assert.notEqual(latent[65], raw[65]);
});

test("V4.1 preserves the newest candidate block even when its score is lowest", () => {
    const scores = Float32Array.from({ length: 20 }, (_, i) => 100 - i);
    scores[13] = 110;
    assert.deepEqual(v41CandidateBlocks(scores, 2), [1, 2]);
});

test("V4.1 chat places the system marker before effort and system content", () => {
    const tokens = [...byteSymbols, ...Object.values(flashSpecials), v41System];
    const vocabulary = createFlashTokenizer(tokens, [], true);
    const messages = [{ role: "system", content: "System text." }, { role: "user", content: "Go." }];
    const render = (ids) => {
        const decoder = new TextDecoder();
        return ids.map((id) => decoder.decode(vocabulary.bytes(id), { stream: true })).join("") + decoder.decode();
    };
    assert.equal(render(vocabulary.chat(messages, true, 25)),
        `${flashSpecials.bos}${v41System}Reasoning Effort: 25 (range 1-100, the higher the value, the more thorough the reasoning)\n\n` +
        `System text.${flashSpecials.user}Go.${flashSpecials.assistant}${flashSpecials.think}`);
    assert.equal(render(vocabulary.chat(messages, true, 0)),
        `${flashSpecials.bos}${v41System}System text.${flashSpecials.user}Go.${flashSpecials.assistant}${flashSpecials.noThink}`);
});
