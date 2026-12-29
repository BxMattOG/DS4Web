import assert from "node:assert/strict";
import { test } from "node:test";
import { loadModel } from "./flash-weights.js";
import { generateGemma } from "./gemma4-engine.js";
import { makeGemmaFixture } from "./gemma4-fixture.js";
import { createGemmaTokenizer } from "./gemma4-tokenizer.js";

const { file, shape } = makeGemmaFixture();
const model = await loadModel(file, shape);
const tokenizer = createGemmaTokenizer(model);
const id = (piece) => model.tokens.indexOf(piece);
const initial = [{ role: "user", content: "hello" }];
const follow = (content) => [...initial, { role: "assistant", content }, { role: "user", content: "again" }];
const opening = tokenizer.chat(initial, false);

// Keep the actual tokenizer, KV histories, commit and rewind logic. Force
// known replies so tests can edit individual IDs or stop exactly at EOS.
function session(gemmaReplyKv, options = {}, gemmaResident) {
    const promptCache = {};
    let scores, next;
    const kernels = {
        gemmaMatvec(tensor, rows) {
            return rows.map(() => {
                const out = new Float32Array(tensor.rows);
                if (tensor === model.head.tensor("token_embd")) out[scores[next++] ?? id("<eos>")] = 1;
                return out;
            });
        },
        gemmaAttention: (queries) => queries, gemmaResident,
    };
    return {
        promptCache,
        async run(messages, reply, overrides = {}) {
            scores = reply;
            next = 0;
            return generateGemma(kernels, model, {
                messages, promptCache, maxTokens: reply.length, gemmaReplyKv, ...options, ...overrides,
            });
        },
    };
}

test("empty markers occur once per historical answer and never restore thought text", () => {
    const marker = { keepEmptyThought: true };
    assert.deepEqual(tokenizer.chat(initial, false, [], marker), opening);
    const turns = follow("<|channel>thought\nprivate<channel|>hello");
    turns.splice(2, 0, { role: "assistant", content: "!" });
    const standard = tokenizer.chat(turns, false).ids;
    const changed = tokenizer.chat(turns, false, [], marker).ids;
    assert.deepEqual(changed, opening.ids.concat(standard.slice(opening.replyStart)));
    assert.deepEqual(changed.slice(opening.ids.length, opening.ids.length + 2), [id("hello"), id("!")]);
    assert.deepEqual(tokenizer.chat(turns, true, [], marker), tokenizer.chat(turns, true));
});

test("only the marker experiment extends an ordinary non-thinking reply", async () => {
    for (const mode of [undefined, "exact", "markers-only", "markers"]) {
        const { run, promptCache } = session(mode);
        const first = await run(initial, [id("!"), id("?"), id("!")]);
        assert.equal(first.promptTokens, opening.ids.length);
        const { ids, replyIds } = promptCache.prefix;
        assert.deepEqual(ids, opening.ids);
        assert.deepEqual(replyIds, mode === "markers" || mode === "exact" ? [id("!"), id("?")] : undefined);
        const next = await run(follow("!?!"), [id("!")]);
        const extra = mode === "markers" ? 2 : 0;
        const markers = mode === "markers" || mode === "markers-only";
        assert.equal(next.reusedReplyTokens, mode ? extra : undefined);
        assert.equal(next.reusedPromptTokens, (markers ? opening.ids.length : opening.replyStart) + extra);
        assert.equal(next.promptTokens, tokenizer.chat(follow("!?!"), false, [], { keepEmptyThought: markers }).ids.length);
    }
});

test("EOS commits the preceding token and an edited answer matches only up to the edit", async () => {
    for (const half of [false, true]) {
        for (const [content, expected] of [["!?", 2], ["!!", 1], ["?!", 0]]) {
            const { run } = session("markers", { gemmaHalfKv: half });
            const first = await run(initial, [id("!"), id("?"), id("<eos>")]);
            assert.equal(first.reason, "eos");
            const next = await run(follow(content), [id("!")]);
            assert.equal(next.reusedReplyTokens, expected);
        }
    }
});

test("exact reuse stops at thought removal, whitespace trimming and BPE changes", async () => {
    for (const [pieces, expected] of [
        [["!", "?", "!"], 2], [["▁", "!", "?"], 0], [["h", "e", "l", "l", "o"], 0],
        [["<|channel>", "!", "<channel|>", "?"], 0],
    ]) {
        const { run } = session("exact", { thinking: true });
        let content = "";
        await run(initial, pieces.map(id), { onToken: ({ text }) => { content += text; } });
        const next = await run(follow(content), [id("!")]);
        assert.equal(next.reusedReplyTokens, expected);
    }
});

test("a gap in evicted reply pages falls back to the protected prompt", async () => {
    for (const edited of [true, false]) {
        const { run } = session("markers");
        await run(initial, Array(300).fill(id("!")));
        const next = await run(follow(edited ? "!!?" : "!".repeat(300)), [id("!")]);
        assert.equal(next.reusedReplyTokens, edited ? 0 : 299);
        assert.equal(next.reusedPromptTokens, opening.ids.length + next.reusedReplyTokens);
    }
});

test("only an exact prompt can reuse the saved scoring row", async () => {
    for (const extra of [0, 1, 2]) {
        const { run, promptCache } = session("markers");
        await run(initial, [id("!"), id("!"), id("!")]);
        const ids = opening.ids.concat(Array(extra).fill(id("!")));
        promptCache.tokenizer = { ...tokenizer, chat: () => ({ ...opening, ids }) };
        const next = await run(initial, [id("!")]);
        assert.equal(next.reusedPromptTokens, ids.length - Number(extra > 0));
    }
});

test("disabled reuse, changes in precision and cancelled generations do not reuse reply rows", async () => {
    for (const change of [{ gemmaReplyKv: "off" }, { gemmaHalfKv: true }]) {
        const { run } = session("markers");
        await run(initial, [id("!"), id("!")]);
        const next = await run(follow("!!"), [id("!")], change);
        assert.equal(next.reusedReplyTokens ?? 0, 0);
    }
    const { run, promptCache } = session("markers");
    const controller = new AbortController();
    await assert.rejects(run(initial, [id("!"), id("!")], {
        signal: controller.signal, onToken: () => controller.abort(),
    }), { name: "AbortError" });
    assert.equal(promptCache.prefix, null);
});

test("a resident greedy pair records both committed inputs but excludes the pending last token", async () => {
    const { run, promptCache } = session("markers", {}, (_model, histories) => ({
        capacity: 512, preferGreedyPairs: true, destroy() {},
        stepPair(token, position) {
            assert.equal(token, id("!"));
            for (const history of histories) {
                const row = new Float32Array(history.stride / 2);
                history.append(position, row, row);
                history.append(position + 1, row, row);
            }
            return { next: [id("?"), id(".")] };
        },
    }));
    const first = await run(initial, [id("!"), id("?"), id(".")]);
    assert.equal(first.residentPairs, 1);
    assert.deepEqual(promptCache.prefix.replyIds, [id("!"), id("?")]);
    const next = await run(follow("!?."), [id("!")]);
    assert.equal(next.reusedReplyTokens, 2);
});
