import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { test } from "node:test";
import { generateFlash } from "./flash-engine.js";
import { makeGlmFixture, makeGlmVisionFixture } from "./flash-fixture.js";
import { BF16 } from "./flash-kernels.js";
import { loadModel } from "./flash-weights.js";
import { glmIndexNorm, glmPool, glmSelectedPositions } from "./glm-layer.js";
import { createGlmTokenizer, glmPieces, glmSpecials } from "./glm-tokenizer.js";
import { glmVisionPatches, loadGlmVision } from "./glm-vision.js";

test("GLM binds the recurrent trunk or shared indexers, without requiring the draft weights", async () => {
    const flash = makeGlmFixture(true);
    const full = makeGlmFixture(false);
    const [recurrent, mla] = await Promise.all([loadModel(flash.file, flash.shape), loadModel(full.file, full.shape)]);
    assert.equal(recurrent.name, "GLM 5.3 Flash");
    assert.equal(mla.name, "GLM 5.3");
    assert.equal(recurrent.layers.length, flash.shape.layers);
    assert.ok(await recurrent.layers[0].plainTable("kda_q_conv"));
    assert.throws(() => recurrent.layers[0].tensor("attn_k_b"), /Missing/);
    assert.throws(() => mla.layers[3].tensor("indexer.proj"), /Missing/);
    assert.equal(mla.layers[6].tensor("indexer.proj").rows, full.shape.indexHeads);
    assert.equal((await mla.head.vector("token_embd", full.bang))[0], -1);
});

test("ChatGLM prepends gMASK/sop, closes empty thinking, and recognizes role stops", async () => {
    const { file, shape } = makeGlmFixture(false);
    const glm = await loadModel(file, shape);
    const tokenizer = createGlmTokenizer(glm);
    const rendered = tokenizer.chat([{ role: "user", content: "Hi" }]).map((id) => glm.tokens[id]);
    assert.deepEqual(rendered, ["[gMASK]", "<sop>", "<|user|>", "H", "i", "<|assistant|>", "<think>", "</think>"]);
    assert.ok(tokenizer.stop(glm.tokens.indexOf("<|observation|>")));
    assert.ok(tokenizer.stop(glm.eos));
    assert.equal(tokenizer.stop(glm.tokens.indexOf("H")), false);
    assert.deepEqual([...glmPieces(" don't 1234!\n \u{1f680}")], [" don", "'t", " ", "123", "4", "!\n", " \u{1f680}"]);
});

test("GLM sparse attention expands selected pools and always includes the unfinished tail", () => {
    assert.deepEqual(glmSelectedPositions([0, 2], 11, 4, 4), [4, 5, 6, 7, 8, 9, 10]);
    assert.deepEqual(glmSelectedPositions([2, 2, 1, 0], 4, 2), [0, 1]);
    const row = glmIndexNorm(Float32Array.of(5, 5), [1, 2], [3, 4]);
    assert.deepEqual([...row], [3, 4]);
    const pooled = glmPool([row, Float32Array.of(10, 11)], [Float32Array.of(100, 0), Float32Array.of(0, 100)]);
    assert.deepEqual([...pooled], [3, 11]);
});

test("GLM Flash binds the separate BF16 vision GGUF and rejects a different patch order or vocabulary", async () => {
    const { file, shape, visionFile, visionShape } = makeGlmVisionFixture();
    const model = await loadModel(file, shape);
    const encoder = await loadGlmVision(visionFile, model, visionShape);
    const tensor = encoder.stem.tensor("patch");
    assert.equal(tensor.type, BF16);
    assert.equal((await tensor.readRows(1, 2)).byteLength, 2 * 1176 * 2);
    await assert.rejects(loadGlmVision(null, model), /Select GLM-5.3-Flash-Vision-Encoder/);
    await assert.rejects(loadGlmVision(visionFile, { ...model, shape: { ...model.shape, arch: "glm-dsa" } }), /does not support images/);
    const wrongTokens = [...model.tokens];
    wrongTokens[visionShape.imageIds.image] = "<wrong>";
    await assert.rejects(loadGlmVision(visionFile, { ...model, tokens: wrongTokens }, visionShape), /image-token IDs/);
    const swapped = Buffer.from(await visionFile.arrayBuffer());
    const name = "model.visual.patch_embed.proj.weight";
    const entry = swapped.indexOf(name);
    assert.ok(entry >= 0);
    const dimensions = entry + name.length + 4;
    swapped.writeBigUInt64LE(3n, dimensions + 2 * 8);
    swapped.writeBigUInt64LE(2n, dimensions + 3 * 8);
    await assert.rejects(loadGlmVision(new Blob([swapped]), model, visionShape), /must have GGML type.*14 x 14 x 2 x 3/);
});

test("GLM bicubic upscale, budgeted downscale, temporal channels and padding match native DS4 patches", () => {
    for (const [width, height, expectedWidth, expectedHeight, hash] of [
        [33, 17, 84, 43, "e35093d3efd00ab1308e93111909e8a4dbc95698d6177a07b1d0f33726a3adbb"],
        [173, 117, 82, 56, "333463ca5016e750b22a4fdd4ada192a2415a1b736053c8c54f9dd35baa8ec93"],
    ]) {
        const rgba = Uint8ClampedArray.from({ length: width * height * 4 }, (_, i) => i % 4 === 3 ? 255 : i * 37 % 256);
        const { patches, cols, rows, contentWidth, contentHeight } = glmVisionPatches({ width, height, rgba }, { minTokens: 3, maxTokens: 6 });
        assert.deepEqual([cols, rows, contentWidth, contentHeight], [6, 4, expectedWidth, expectedHeight]);
        const le = Buffer.allocUnsafe(patches.length * 4);
        for (const [i, value] of patches.entries()) le.writeFloatLE(value, i * 4);
        assert.equal(createHash("sha256").update(le).digest("hex"), hash);
    }
});

test("GLM image prompts replace only image placeholders and account for them in context length", async () => {
    const { file, shape } = makeGlmFixture(true);
    const model = await loadModel(file, shape);
    const data = (n) => Float32Array.from({ length: n * shape.embedding }, (_, i) => 1 + Math.floor(i / shape.embedding));
    const images = [{ cols: 2, rows: 1, data: data(2) }, { cols: 1, rows: 1, data: data(1) }];
    const messages = [{ role: "user", content: "hi" }], imageRows = new Map();
    const tokens = createGlmTokenizer(model).chat(messages, false, 75, { images, imageRows });
    const { imageStart, image, imageEnd } = glmSpecials;
    assert.deepEqual(tokens.map((id) => model.tokens[id]), [
        "[gMASK]", "<sop>", "<|user|>", imageStart, image, image, imageEnd, imageStart, image, imageEnd,
        "h", "i", "<|assistant|>", "<think>", "</think>",
    ]);
    assert.deepEqual([...imageRows].map(([i, row]) => [i, row[0]]), [[4, 1], [5, 2], [8, 1]]);
    await assert.rejects(generateFlash(null, { ...model, context: tokens.length }, { messages, images, maxTokens: 1 }),
        /Prompt \(15 tokens\) plus generation \(1\) exceeds the 15-token context/);
});
