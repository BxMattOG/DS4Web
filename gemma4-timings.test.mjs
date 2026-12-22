import assert from "node:assert/strict";
import { test } from "node:test";
import { loadModel } from "./flash-weights.js";
import { generateGemma } from "./gemma4-engine.js";
import { makeGemmaFixture } from "./gemma4-fixture.js";
import { createGemmaTimings } from "./gemma4-timings.js";

test("Gemma timings count new prompt rows and output token intervals, including token ID zero", () => {
    let time = 30;
    const timings = createGemmaTimings(10, () => time);
    timings.onPrefillStart(40);
    time += 200;
    timings.onPrefillEnd();
    time += 5;
    timings.onToken(0);
    time += 150;
    timings.onToken(1);
    time += 50;
    timings.onToken(2);
    time += 30;
    timings.onToken(undefined);
    assert.deepEqual(timings.reports({ promptTokens: 50, generated: 3 }), [
        "Prefill: 10 new, 40 reused, 200.0 ms (50.00 tokens/s).",
        "Worker time to first token: 225.0 ms.",
        "Decode: 10.00 tokens/s from first to last token. Second token gap: 150.0 ms.",
    ]);
});

test("Gemma timings handle a complete disk prefix and EOS before any output", async () => {
    const { file, shape } = makeGemmaFixture();
    const model = await loadModel(file, shape);
    const timings = createGemmaTimings(0, () => 0);
    const result = await generateGemma({
        gemmaMatvec(tensor, rows) {
            assert.equal(tensor, model.head.tensor("token_embd"));
            return rows.map(() => {
                const scores = new Float32Array(tensor.rows);
                scores[model.specialIds[1]] = 10;
                return scores;
            });
        },
    }, model, {
        messages: [{ role: "user", content: "hello" }], maxTokens: 2,
        checkpoint: { read: (_, ids) => ({ position: ids.length, hidden: new Float32Array(shape.embedding) }) },
        onPrefillStart: timings.onPrefillStart, onPrefillEnd: timings.onPrefillEnd,
        onToken: ({ id }) => timings.onToken(id),
    });
    assert.equal(result.generated, 0);
    assert.deepEqual(timings.reports(result), [
        `Prefill skipped: all ${result.promptTokens} prompt tokens reused.`,
        "No output token before EOS.",
        "Decode rate requires at least two output tokens.",
    ]);
});

test("Gemma timings omit invalid rates for a short response or low-resolution timer", () => {
    const timings = createGemmaTimings(0, () => 0);
    timings.onPrefillStart(0);
    timings.onPrefillEnd();
    timings.onToken(1);
    const single = timings.reports({ promptTokens: 1, generated: 1 });
    assert.match(single[0], /below timer resolution/);
    assert.match(single[2], /requires at least two/);
    timings.onToken(2);
    assert.match(timings.reports({ promptTokens: 1, generated: 2 })[2], /below timer resolution/);
});
