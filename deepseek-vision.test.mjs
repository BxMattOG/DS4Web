import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { test } from "node:test";
import { createEngramLookup } from "./deepseek41-engram.js";
import { deepSeekImageLayout, deepSeekVisionPatches, loadDeepSeekVision, v41ImageMarker } from "./deepseek-vision.js";
import { makeDeepSeekVisionFixture, makeGenerationFixture } from "./flash-fixture.js";
import { createFlashLayerState, decodeFlashImageBlock, embeddingStreams, flashImageRawBounds } from "./flash-layer.js";
import { createFlashTokenizer } from "./flash-tokenizer.js";
import { loadModel } from "./flash-weights.js";

test("DeepSeek vision pairs the sidecar by revision and requires V4.1 router biases", async () => {
    const f = makeDeepSeekVisionFixture(true);
    const model = await loadModel(f.file, f.shape);
    const encoder = await loadDeepSeekVision(f.visionFile, model, f.visionShape);
    assert.equal(encoder.layers.length, 32);
    await assert.rejects(loadDeepSeekVision(f.visionFile, { ...model, visualRouting: false }, f.visionShape),
        /missing its visual router biases/);
    await assert.rejects(loadDeepSeekVision(f.visionFile, { ...model, sourceRevision: "different" }, f.visionShape),
        /does not match the language checkpoint revision/);
    await assert.rejects(loadDeepSeekVision(f.visionFile, { ...model, shape: { ...model.shape, variant: "flash" } }),
        /GGUF is text-only/);
});

test("DeepSeek image resize, padding, and natural patch order match the native preprocessors", () => {
    for (const [v41, width, height, grid, hash] of [
        [false, 3937, 293, [144, 18, 2016, 252], "6566bed732faed90beff5b7ef73b5fabb46b2c8e60697ec4264614852d3bfae0"],
        [true, 63, 87, [33, 46, 462, 638], "42129c5ab07b664dfdd8e9b7464a557e536437ccc8313885516f396dcb7d4d97"],
    ]) {
        const rgba = Uint8ClampedArray.from({ length: width * height * 4 }, (_, i) => i % 4 === 3 ? 255 : i * 37 % 256);
        const { patches, cols, rows, contentWidth, contentHeight } = deepSeekVisionPatches({ width, height, rgba }, v41);
        assert.deepEqual([cols, rows, contentWidth, contentHeight], grid);
        const le = Buffer.allocUnsafe(patches.length * 4);
        for (const [i, value] of patches.entries()) le.writeFloatLE(value, i * 4);
        assert.equal(createHash("sha256").update(le).digest("hex"), hash);
    }
});

test("DeepSeek chat uses native typed image rows or V4.1's shared image token", async () => {
    for (const v41 of [false, true]) {
        const { file, shape } = makeDeepSeekVisionFixture(v41);
        const model = await loadModel(file, shape), e = shape.embedding;
        const tokenizer = createFlashTokenizer(model.tokens, model.merges, v41);
        const data = Float32Array.from({ length: 6 * e }, (_, i) => 1 + Math.floor(i / e));
        const sentinels = Array.from({ length: 5 }, (_, type) => new Float32Array(e).fill(-1 - type));
        const imageRows = new Map(), imageSpans = [];
        const prompt = tokenizer.chat([{ role: "user", content: "a" }], false, 75,
            { images: [{ cols: 2, rows: 3, data, sentinels }], imageRows, imageSpans });
        const { tokens, imageStart } = deepSeekImageLayout(2, 3, 2, v41);
        // Native C layout for a 2 x 3 grid starting at absolute slot 2.
        const types = v41 ? [0, 2, 2, 3, 2, 2, 3, 2, 2, 3, 4] : [1, 0, 2, 2, 2, 2, 3, 3, 2, 1, 2, 1, 3, 1, 4];
        const pixels = v41 ? [1, 2, 3, 4, 5, 6] : [1, 3, 2, 4, 5, 6];
        assert.deepEqual(tokens.map(([type]) => type), types);
        assert.deepEqual(imageSpans, [{ start: 2, imageStart: v41 ? 2 : 3, end: 2 + types.length }]);
        assert.equal(imageStart, imageSpans[0].imageStart);
        const marker = model.tokens.indexOf(v41ImageMarker);
        assert.deepEqual(prompt.slice(2, 2 + types.length), types.map((type) => v41 ? marker : shape.vocab + type));
        assert.deepEqual([...imageRows.values()].map((row) => row[0]).filter((x) => x > 0), pixels);
        assert.equal(model.tokens[prompt[types.length + 2]], "a");
        if (v41) {
            const lookup = createEngramLookup(model.engram);
            lookup(prompt[0]);
            lookup(prompt[1]);
            assert.equal(lookup(marker, true), null);
            assert.deepEqual(lookup(prompt[types.length + 2]), createEngramLookup(model.engram)(prompt[types.length + 2]));
        }
    }
});

test("Vision Experimental looks ahead only in raw image KV and commits both caches together", async () => {
    const { file, shape } = makeGenerationFixture(4, { variant: "vision-exp" });
    const model = await loadModel(file, shape), weights = model.layers[2];
    const tensor = weights.tensor("attn_kv"), vector = weights.vector;
    weights.vector = (name, row) => {
        assert.notEqual(name, "ffn_gate_tid2eid", "A visual token must not use the text hash router");
        return vector(name, row);
    };
    const state = createFlashLayerState(), original = structuredClone(state), visible = [];
    const input = embeddingStreams(new Float32Array(shape.embedding));
    const dims = { ...model.shape, indexTopK: 2 };
    let kv = 0, failure = true;
    const kernels = {
        async matvec(t, _, start, count = t.rows) {
            const out = new Float32Array(count);
            if (t === tensor) out[kv++] = 1;
            return out;
        },
        async attention(q, keys) {
            visible.push(keys.length / shape.width);
            if (failure && visible.length === 4) throw new Error("injected image prefill error");
            return new Float32Array(q.length);
        },
    };
    const bias = Float32Array.of(0, 20, 30);
    const run = () => decodeFlashImageBlock(kernels, weights, state, Array(8).fill(input), dims, 2, 3, bias);
    await assert.rejects(run(), /injected image prefill error/);
    assert.deepEqual(state, original);
    visible.length = kv = 0;
    failure = false;
    const result = await run();
    assert.deepEqual(visible, [1, 2, 3, 9, 9, 9, 9, 10]);
    assert.ok(result.every(({ selected }) => selected.map(({ id }) => id).join() === "2,1"));
    assert.deepEqual([state.position, state.raw.length, state.compressed.length, state.index.compressed.length], [8, 8, 2, 2]);
    assert.deepEqual([129, 130, 300, 401].map((q) => flashImageRawBounds(q, 130, 401)),
        [[2, 129], [3, 400], [130, 400], [274, 401]]);
});
