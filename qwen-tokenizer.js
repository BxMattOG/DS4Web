import { createByteBpe } from "./flash-tokenizer.js";

const qwenPattern = /'(?:[sStTmMdD]|[rR][eE]|[vV][eE]|[lL][lL])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\p{White_Space}\p{L}\p{M}\p{N}]+[\r\n]*|\p{White_Space}*[\r\n]+|\p{White_Space}+(?![^\p{White_Space}])|\p{White_Space}+|[\s\S]/gu;
const qwen38High = "Reasoning effort is set to xhigh. Please think carefully through the task, " +
    "validate key assumptions, consider plausible alternatives, and prioritize " +
    "correctness, consistency, and clarity in the final answer.";

export function* qwenPieces(text) {
    for (const match of text.matchAll(qwenPattern)) yield match[0];
}

export function createQwenTokenizer(model) {
    const endOfText = model.tokens.indexOf("<|endoftext|>");
    if (endOfText < 0) throw new Error("Qwen tokenizer end-of-text token is missing.");
    const ranked = model.pre === "qwen4";
    const { vocab, encode, bytes } = ranked ? createByteBpe(model.tokens, [], qwenPieces, 0, endOfText) :
        createByteBpe(model.tokens, model.merges, qwenPieces);
    const is35 = model.shape.variant === "qwen35";
    function id(marker) {
        const token = vocab.get(marker);
        if (token === undefined || token < endOfText) throw new Error(`Qwen special token ${marker} is missing.`);
        return token;
    }
    const start = id("<|im_start|>"), end = id("<|im_end|>");
    const think = id("<think>"), finish = id("</think>");
    function appendImage(out, imageRows, imageSpans, { cols, rows, data }) {
        const width = model.shape.embedding;
        if (!Number.isSafeInteger(cols) || cols < 1 || !Number.isSafeInteger(rows) || rows < 1 ||
            !(data instanceof Float32Array) || data.length !== rows * cols * width) {
            throw new Error("Invalid Qwen image embedding grid.");
        }
        out.push(id("<|vision_start|>"));
        imageSpans.push({ start: out.length, cols, rows });
        const pad = id("<|image_pad|>");
        for (let i = 0; i < data.length; i += width) {
            imageRows.set(out.length, data.subarray(i, i + width));
            out.push(pad);
        }
        out.push(id("<|vision_end|>"));
    }
    return {
        bytes, encode,
        stop: (token) => token === end || token === endOfText,
        chat(messages, thinking = false, _effort, { images = [], imageRows = new Map(), imageSpans = [] } = {}) {
            if (messages.at(-1)?.role !== "user") throw new Error("A Qwen chat prompt must end in a user message.");
            const out = [];
            function open(role) {
                out.push(start);
                encode(role, out);
                encode("\n", out);
            }
            function close() {
                out.push(end);
                encode("\n", out);
            }
            const system = messages[0].role === "system" ? messages[0].content : null;
            if (is35) {
                open("system");
                encode(`Reasoning effort is set to ${thinking ? "high" : "off"}.`, out);
                close();
            } else if (thinking || system) {
                open("system");
                if (thinking) {
                    encode(qwen38High, out);
                    if (system) encode("\n\n", out);
                }
                if (system) encode(system, out);
                close();
            }
            for (const [i, { role, content }] of messages.entries()) {
                if (role === "system" && i === 0 && !is35) continue;
                if (role !== "system" && role !== "user" && role !== "assistant") {
                    throw new Error(`Unsupported Qwen chat role: ${role}.`);
                }
                open(role);
                if (i === messages.length - 1) {
                    for (const image of images) appendImage(out, imageRows, imageSpans, image);
                }
                encode(content, out);
                close();
            }
            open("assistant");
            out.push(think);
            if (is35) {
                if (!thinking) out.push(finish);
            } else if (thinking) {
                encode("\n", out);
            } else {
                encode("\n\n", out);
                out.push(finish);
                encode("\n\n", out);
            }
            return out;
        },
    };
}
