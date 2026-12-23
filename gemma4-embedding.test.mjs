import assert from "node:assert/strict";
import { test } from "node:test";
import { setImmediate } from "node:timers/promises";
import { loadModel } from "./flash-weights.js";
import { gemmaEmbeddingReads, gemmaPrefillEmbeddings, generateGemma } from "./gemma4-engine.js";
import { makeGemmaFixture, gemmaScalarProjection } from "./gemma4-fixture.js";
import { createGemmaDecoder } from "./gemma4-layer.js";
import { createGemmaTokenizer } from "./gemma4-tokenizer.js";

test("prefill reads each text ID once, refills free slots and restores token order", async () => {
    const ids = [3, 5, 3, 1, 5, 2, 8, 1, 6, 8];
    const starts = [], pending = new Map();
    const decoder = { begin(id) {
        starts.push(id);
        const { promise, resolve } = Promise.withResolvers();
        pending.set(id, () => resolve(Float32Array.of(id)));
        return promise;
    } };
    const result = gemmaPrefillEmbeddings(decoder, ids, ids.map((_, i) => i), new Map());
    assert.equal(gemmaEmbeddingReads, 4);
    assert.deepEqual(starts, [3, 5, 1, 2]);
    pending.get(1)();
    await setImmediate();
    assert.deepEqual(starts, [3, 5, 1, 2, 8]);
    pending.get(8)();
    await setImmediate();
    assert.deepEqual(starts, [3, 5, 1, 2, 8, 6]);
    for (const id of [6, 2, 5, 3]) pending.get(id)();
    assert.deepEqual(await result, ids.map((id) => Float32Array.of(id)));
});

test("media overrides stay positional even when text shares their ID", async () => {
    const { file, shape } = makeGemmaFixture();
    const model = await loadModel(file, shape);
    const decoder = createGemmaDecoder({}, model);
    const row = await decoder.begin(7);
    const a = new Float32Array(shape.embedding).fill(1), b = new Float32Array(shape.embedding).fill(-1);
    const positions = [50, 51, 52, 53], media = new Map([[50, a], [52, b]]);
    const reads = [], vector = model.head.vector;
    model.head.vector = (name, id) => {
        reads.push([name, id]);
        return vector(name, id);
    };
    const batch = () => gemmaPrefillEmbeddings(decoder, [7, 7, 7, 7], positions, media);
    assert.deepEqual(await batch(), [a, row, b, row]);
    assert.deepEqual(reads, [["token_embd", 7]]);
    media.set(52, new Float32Array(2));
    await assert.rejects(batch(), /media rows/);
});

for (const cancel of [true, false]) {
    test(`prefill stops scheduling embedding reads after ${cancel ? "cancellation" : "a read error"}`, async () => {
        const ids = Array.from({ length: 32 }, (_, i) => i);
        const controller = new AbortController(), error = new Error("stop embedding reads");
        const pending = [];
        const decoder = { begin() {
            const job = Promise.withResolvers();
            pending.push(job);
            return job.promise;
        } };
        const result = gemmaPrefillEmbeddings(decoder, ids, ids, new Map(), controller.signal);
        assert.equal(pending.length, gemmaEmbeddingReads);
        if (cancel) {
            controller.abort(error);
            pending[0].resolve(Float32Array.of(0));
        } else pending[0].reject(error);
        await assert.rejects(result, (reason) => reason === error);
        for (const job of pending.slice(1)) job.resolve(Float32Array.of(1));
        await setImmediate();
        assert.equal(pending.length, gemmaEmbeddingReads);
    });
}

for (const batch of [32, 96]) {
    test(`Gemma generation deduplicates within each ${batch}-row batch and skips reused prompt rows`, async () => {
        const { file, shape } = makeGemmaFixture();
        const model = await loadModel(file, shape);
        const messages = [{ role: "user", content: "hello ".repeat(24) }];
        const { ids } = createGemmaTokenizer(model).chat(messages, false);
        const decoder = createGemmaDecoder({}, model), expected = [];
        for (const id of ids) expected.push(await decoder.begin(id));
        const tensor = model.head.tensor("token_embd"), read = tensor.readRows;
        const reads = [], inputs = [];
        tensor.readRows = async (start, count) => {
            if (count === 1) reads.push(start);
            return read(start, count);
        };
        const kernels = {
            gemmaPrefillRows: batch,
            gemmaMatvec: gemmaScalarProjection,
            gemmaAttention: (queries) => queries,
            gemmaPrefillLayers(_, rows) { inputs.push(...rows); return null; },
        };
        const promptCache = {};
        const run = () => generateGemma(kernels, model, { messages, maxTokens: 1, promptCache });
        await run();
        const unique = [];
        for (let i = 0; i < ids.length; i += batch) unique.push(...new Set(ids.slice(i, i + batch)));
        assert.deepEqual(reads, unique);
        assert.equal(reads.length, batch === 32 ? 27 : 19);
        assert.deepEqual(inputs, expected);
        reads.length = 0;
        assert.equal((await run()).reusedPromptTokens, ids.length);
        assert.deepEqual(reads, []);
    });
}
