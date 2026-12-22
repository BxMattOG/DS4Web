import assert from "node:assert/strict";
import { test } from "node:test";
import { generateFlash } from "./flash-engine.js";
import { makeMistralFixture, makeMistralVisionFixture } from "./flash-fixture.js";
import { IQ2_XXS, MXFP4, Q2_K } from "./flash-kernels.js";
import { byteSymbols } from "./flash-tokenizer.js";
import { loadModel } from "./flash-weights.js";
import { mistralRoute, mistralSquaredRelu, mistralWrite } from "./mistral-layer.js";
import { createMistralTokenizer, tekkenPieces } from "./mistral-tokenizer.js";
import { loadMistralVision, mistralImagePatches } from "./mistral-vision.js";

test("Mistral loads mixer-only, FFN-only, and combined blocks with the checkpoint's routed quantization", async () => {
    const options = [[false, MXFP4, "score"], [true, IQ2_XXS, "logit"]];
    for (const [flash, type, bias] of options) {
        const { file, shape } = makeMistralFixture(flash, "M-*E");
        const model = await loadModel(file, shape);
        assert.equal(model.shape.biasSpace, bias);
        assert.throws(() => model.layers[0].tensor("ffn_up"), /Missing/);
        assert.throws(() => model.layers[1].tensor("attn_q"), /Missing/);
        assert.equal(model.layers[2].tensor("ffn_up_exps").type, type);
        assert.equal(model.layers[2].tensor("ffn_down_exps").type, Q2_K);
        await assert.rejects(loadModel(file, { ...shape, layers: 2 }), /Unexpected Mistral 5 model shape/);
    }
});

test("Tekken uses token ranks rather than merge records and never emits reserved IDs from plain text", () => {
    const special = ["<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
        "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[THINK]", "ab"];
    const tokens = [...special, ...byteSymbols, "bc", "abc"];
    const tokenizer = createMistralTokenizer({ tokens, specialCount: special.length });
    assert.deepEqual(tokenizer.encode("ab"), [special.length + 97, special.length + 98]);
    assert.deepEqual(tokenizer.encode("abc"), [tokens.indexOf("abc")]);
    assert.deepEqual([...tekkenPieces("HTTPServer12345 Caff\u00e8 \u4e16\u754c")],
        ["HTTPServer", "12", "345", " Caff\u00e8", " \u4e16\u754c"]);
    const ids = tokenizer.chat([{ role: "system", content: "a" }, { role: "user", content: "b" }], true, "max");
    const pieces = (from, to) => new TextDecoder().decode(Uint8Array.from(
        ids.slice(from, to).flatMap((id) => [...tokenizer.bytes(id)])));
    assert.equal(pieces(0, 4), "<s>[SYSTEM_PROMPT]a[/SYSTEM_PROMPT]");
    assert.equal(pieces(4), '[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]b[/INST][THINK]');
});

test("Mistral uses bias only for selection and preserves expert weights for extreme negative logits", () => {
    const logits = Float32Array.of(0, 4), bias = Float32Array.of(0.6, 0);
    assert.equal(mistralRoute(logits, bias, 1, 3.16, "score")[0].id, 0);
    assert.equal(mistralRoute(logits, bias, 1, 3.16, "logit")[0].id, 1);
    const selected = mistralRoute(Float32Array.of(-1000, -1001), Float32Array.of(0, 0), 2, 3.16, "logit");
    assert.ok(Math.abs(selected[0].weight / selected[1].weight - Math.E) < 1e-6);
});

test("wide residual writes apply learned retention and inject squared-ReLU outputs", () => {
    const residual = Float32Array.of(1, 2, 3), update = mistralSquaredRelu(Float32Array.of(2), 0);
    assert.deepEqual([...mistralWrite(residual, update, [0, 0, 0], [0, 0, 0], 0.5)], [4.75, 5.5, 6.25]);
    assert.deepEqual([...mistralSquaredRelu(Float32Array.of(-1000, 1000), 16)], [0, 256]);
});

test("Mistral finds the appended encoder without reading language weights and supports a sidecar override", async () => {
    const { file, textFile, encoder, shape } = makeMistralVisionFixture();
    const base = Math.ceil(textFile.size / 65536) * 65536;
    const guarded = { size: file.size, slice(start, end) {
        assert.ok(end <= 64 * 1024 || start >= base, `Unexpected language weight read ${start}-${end}`);
        return file.slice(start, end);
    } };
    const embedded = await loadMistralVision(guarded, shape.embedding);
    const sidecar = await loadMistralVision(new Blob(["invalid embedded encoder"]), shape.embedding, encoder);
    assert.deepEqual(embedded.shape, sidecar.shape);
    assert.deepEqual(await embedded.stem.tensor("proj2").readRows(0, 2), await sidecar.stem.tensor("proj2").readRows(0, 2));
    await assert.rejects(loadMistralVision(textFile, shape.embedding), /no built-in vision encoder/);
    await assert.rejects(loadMistralVision(file, shape.embedding + 1), /projection width/);
    const corrupted = new Blob([file.slice(0, base), "BAD!"]);
    await assert.rejects(loadMistralVision(corrupted, shape.embedding), /Truncated GGUF header/);
});

test("Mistral bilinear resize clamps the edge pixels and flattens patches channel-first", () => {
    const rgba = Uint8ClampedArray.of(255, 0, 0, 255, 0, 0, 255, 255);
    const { patches, cols, rows } = mistralImagePatches({ width: 2, height: 1, rgba },
        { patch: 2, merge: 2, maxSide: 4, mean: [0, 0, 0], std: [1, 1, 1] });
    assert.deepEqual([cols, rows], [2, 2]);
    assert.deepEqual([...patches.slice(0, 24)], [
        1, 0.75, 1, 0.75, 0, 0, 0, 0, 0, 0.25, 0, 0.25,
        0.25, 0, 0.25, 0, 0, 0, 0, 0, 0.75, 1, 0.75, 1,
    ]);
});

test("Mistral chat interleaves projected image rows and text, and counts all image slots against context", async () => {
    const { file, shape } = makeMistralFixture(false, "-");
    const model = await loadModel(file, shape);
    const width = shape.embedding;
    const data = Float32Array.from({ length: 4 * width }, (_, i) => 1 + Math.floor(i / width));
    const images = [{ cols: 2, rows: 2, data, breaks: true }, { cols: 1, rows: 1, data: data.subarray(0, width), breaks: false }];
    const imageRows = new Map();
    const messages = [{ role: "user", content: "a" }];
    const tokens = createMistralTokenizer(model).chat(messages, false, "high", { images, imageRows });
    assert.deepEqual(tokens.map((id) => model.tokens[id]),
        ["<s>", "[INST]", "[IMG]", "[IMG]", "[IMG_BREAK]", "[IMG]", "[IMG]", "[IMG_END]", "[IMG]", "a", "[/INST]"]);
    assert.deepEqual([...imageRows].map(([position, row]) => [position, row[0]]), [[2, 1], [3, 2], [5, 3], [6, 4], [8, 1]]);
    await assert.rejects(generateFlash(null, { ...model, context: tokens.length }, { messages, images, maxTokens: 1 }),
        /Prompt \(11 tokens\) plus generation \(1\) exceeds the 11-token context/);
});

test("Mistral binds the draft only when requested and selects the released Nano and Flash layouts", async () => {
    for (const flash of [false, true]) {
        const { file, shape } = makeMistralFixture(flash, "M-*E", { mtp: "moe" });
        assert.equal((await loadModel(file, shape)).mtp, undefined);
        const { mtp } = await loadModel(file, shape, { mistralMtp: true });
        assert.ok(mtp.attention && mtp.indexer && mtp.moe);
        assert.equal(mtp.shortcut, !flash);
        assert.equal(mtp.weights.tensor("eh_proj").columns, 2 * shape.embedding);
    }
    const { file, shape } = makeMistralFixture(false, "-", { mtp: "dense" });
    const { mtp } = await loadModel(file, shape, { mistralMtp: true });
    assert.ok(mtp.dense);
    assert.equal(mtp.attention, false);
});

test("Selecting Mistral MTP rejects absent or incomplete draft weights without breaking text generation", async () => {
    const plain = makeMistralFixture(false, "M");
    await assert.rejects(loadModel(plain.file, plain.shape, { mistralMtp: true }), /does not declare a supported built-in MTP/);
    const { file, shape } = makeMistralFixture(false, "M", { mtp: "moe" });
    const bytes = Buffer.from(await file.arrayBuffer());
    const offset = bytes.indexOf("mtp.attn_v.weight");
    assert.ok(offset >= 0);
    bytes.write("mtp.attn_X.weight", offset);
    const incomplete = new Blob([bytes]);
    assert.equal((await loadModel(incomplete, shape)).layers.length, 1);
    await assert.rejects(loadModel(incomplete, shape, { mistralMtp: true }), /Incomplete Mistral MTP attention tensors/);
});

test("Mistral prefill shares projections within a chunk without exposing future keys or saving verifier state", async () => {
    const { file, shape, bang } = makeMistralFixture(true, "M*E");
    const model = await loadModel(file, shape), output = model.head.tensor("output");
    const q = model.layers[0].tensor("gdp_q"), batches = [], visible = [], progress = [];
    const kernels = {
        matvec(tensor, x, start, count = tensor.rows) {
            const result = new Float32Array(count);
            if (tensor === output) result[bang] = 1;
            return result;
        },
        matvecBatch(tensor, rows, start, count) {
            if (tensor === q) batches.push(rows.length);
            return rows.map((x) => this.matvec(tensor, x, start, count));
        },
        createGdpState() {
            const step = (q, k, v) => v.slice(0, shape.valueHeads * shape.valueHeadWidth);
            step.save = () => assert.fail("Prompt prefill is not speculative verification.");
            return step;
        },
        indexScores(q, keys) {
            visible.push(keys.length);
            return new Float32Array(keys.length);
        },
        attention: (query) => new Float32Array(query.length),
        mistralFfn(up, down, inputs, clamp, routes) {
            const experts = up.rows / down.columns;
            return inputs.map(() => new Float32Array(down.rows / experts));
        },
    };
    const tokens = [];
    const result = await generateFlash(kernels, model, {
        messages: [{ role: "user", content: "a".repeat(15) }], maxTokens: 1,
        onToken: ({ id }) => tokens.push(id),
        onProgress({ stage, first, current, layer }) {
            if (stage === "prefill" && layer === 0) progress.push([first, current]);
        },
    });
    assert.deepEqual(result, { generated: 1, reason: "length", promptTokens: 18 });
    assert.deepEqual(tokens, [bang]);
    assert.deepEqual(batches, [8, 8, 2]);
    assert.deepEqual(progress, [[1, 8], [9, 16], [17, 18]]);
    assert.deepEqual(visible, Array.from({ length: 14 }, (_, i) => 5 + i));
});
