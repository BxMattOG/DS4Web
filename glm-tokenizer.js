import { createByteBpe } from "./flash-tokenizer.js";

// Preserve DS4's ChatGLM4 character classes instead of depending on the browser's Unicode version.
const digits = [0x30, 0x0660, 0x06f0, 0x07c0, 0x0966, 0x09e6, 0x0a66, 0x0ae6,
    0x0b66, 0x0be6, 0x0c66, 0x0ce6, 0x0d66, 0x0de6, 0x0e50, 0x0ed0, 0x0f20,
    0x1040, 0x1090, 0x17e0, 0x1810, 0xff10];
const symbols = [
    [0xa1, 0xa9], [0xab, 0xac], [0xae, 0xb1], [0xb4, 0xb4], [0xb6, 0xb8], [0xbb, 0xbb],
    [0xbf, 0xbf], [0xd7, 0xd7], [0xf7, 0xf7], [0x2c2, 0x2df], [0x2e5, 0x2eb], [0x2ed, 0x2ff],
    [0x375, 0x37e], [0x384, 0x385], [0x387, 0x387], [0x55a, 0x55f], [0x589, 0x58a], [0x5be, 0x5c0],
    [0x5c3, 0x5c3], [0x5c6, 0x5c7], [0x609, 0x60a], [0x60c, 0x60d], [0x61b, 0x61b], [0x61e, 0x61f],
    [0x66a, 0x66a], [0x66d, 0x66d], [0x6d4, 0x6d4], [0x2000, 0x206f], [0x20a0, 0x20cf],
    [0x2100, 0x214f], [0x2190, 0x23ff], [0x2460, 0x24ff], [0x2500, 0x2775], [0x2794, 0x2bff],
    [0x2e00, 0x2e7f], [0x3000, 0x303f], [0xfd3e, 0xfd3f], [0xfe10, 0xfe6f],
    [0xff01, 0xff0f], [0xff1a, 0xff20], [0xff3b, 0xff40], [0xff5b, 0xff65], [0x1f000, 0x1faff],
];
const space = (c) => c === 32 || (c >= 9 && c <= 13) || (c >= 0x2000 && c <= 0x200a) ||
    c === 0x85 || c === 0xa0 || c === 0x1680 || c === 0x2028 || c === 0x2029 || c === 0x202f ||
    c === 0x205f || c === 0x3000;
const newline = (c) => c === 10 || c === 13;
const number = (c) => digits.some((n) => c >= n && c <= n + 9);
const letter = (c) => c < 128 ? (c >= 65 && c <= 90) || (c >= 97 && c <= 122) : c >= 128 &&
    !space(c) && !number(c) && !symbols.some(([lo, hi]) => c >= lo && c <= hi);

export function* glmPieces(text) {
    const at = (pos) => text.codePointAt(pos);
    const next = (pos) => pos + (at(pos) > 0xffff ? 2 : 1);
    const punct = (pos) => pos < text.length && !space(at(pos)) && !number(at(pos)) && !letter(at(pos));
    for (let pos = 0; pos < text.length;) {
        const start = pos;
        const c = at(pos);
        const following = next(pos);
        const contraction = c === 39 && /^'(?:[sStTmMdD]|[rR][eE]|[vV][eE]|[lL][lL])/.exec(text.slice(pos, pos + 3));
        if (contraction) {
            pos += contraction[0].length;
        } else if (!newline(c) && !number(c) && (letter(c) || letter(at(following)))) {
            pos = following;
            while (letter(at(pos))) pos = next(pos);
        } else if (number(c)) {
            for (let count = 0; count < 3 && number(at(pos)); count++) pos = next(pos);
        } else if (punct(c === 32 ? following : pos)) {
            pos = c === 32 ? following : pos;
            while (punct(pos)) pos = next(pos);
            while (newline(at(pos))) pos++;
        } else if (space(c)) {
            let scan = pos, last = pos, lineEnd = 0, count = 0;
            while (space(at(scan))) {
                last = scan;
                if (newline(at(scan))) lineEnd = scan + 1;
                scan = next(scan);
                count++;
            }
            pos = lineEnd || (count > 1 && scan < text.length ? last : scan);
        } else {
            pos = following;
        }
        yield text.slice(start, pos);
    }
}

export const glmSpecials = {
    eos: "<|endoftext|>", sop: "<sop>", system: "<|system|>", user: "<|user|>", assistant: "<|assistant|>",
    observation: "<|observation|>", start: "<think>", end: "</think>",
    imageStart: "<|begin_of_image|>", image: "<|image|>", imageEnd: "<|end_of_image|>",
};

export function createGlmTokenizer(model) {
    const { vocab, encode, bytes } = createByteBpe(model.tokens, model.merges, glmPieces);
    const id = (name) => {
        const token = vocab.get(glmSpecials[name]);
        if (token === undefined) throw new Error(`GLM tokenizer marker missing: ${glmSpecials[name]}.`);
        return token;
    };
    const eos = model.eos ?? id("eos");
    const bos = model.bos ?? id("sop");
    if (bos >= model.tokens.length || eos >= model.tokens.length) throw new Error("Invalid GLM BOS or EOS token ID.");
    const sop = vocab.get(glmSpecials.sop);
    const stop = new Set([eos, ...["system", "user", "assistant", "observation"].map((name) => vocab.get(glmSpecials[name]))]);
    return {
        bytes,
        stop: (token) => stop.has(token),
        chat(messages, thinking = false, _effort, { images = [], imageRows = new Map() } = {}) {
            if (messages.at(-1)?.role !== "user") throw new Error("A GLM chat prompt must end in a user message.");
            const output = [bos];
            if (sop !== undefined) output.push(sop);
            if (thinking) {
                output.push(id("system"));
                encode("Reasoning Effort: High", output);
            }
            for (const [i, { role, content }] of messages.entries()) {
                if (role !== "system" && role !== "user" && role !== "assistant") {
                    throw new Error(`Unsupported GLM chat role: ${role}.`);
                }
                if (role === "system" && !content) continue;
                output.push(id(role));
                if (role === "assistant") output.push(id("start"), id("end"));
                if (i === messages.length - 1) {
                    for (const { cols, rows, data } of images) {
                        const width = model.shape.embedding;
                        if (!Number.isSafeInteger(cols) || cols < 1 || !Number.isSafeInteger(rows) || rows < 1 ||
                            !(data instanceof Float32Array) || data.length !== rows * cols * width) {
                            throw new Error("Invalid GLM image embedding grid.");
                        }
                        const image = id("image");
                        output.push(id("imageStart"));
                        for (let offset = 0; offset < data.length; offset += width) {
                            imageRows.set(output.length, data.subarray(offset, offset + width));
                            output.push(image);
                        }
                        output.push(id("imageEnd"));
                    }
                }
                encode(content, output);
            }
            output.push(id("assistant"), id("start"));
            if (!thinking) output.push(id("end"));
            return output;
        },
    };
}
