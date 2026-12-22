import { createByteBpe } from "./flash-tokenizer.js";

const letter = /\p{L}/u;
const mark = /\p{M}/u;
const upper = /[\p{Lu}\p{Lt}]/u;
const lower = /\p{Ll}/u;
const numeric = /\p{N}/u;
const space = /\p{White_Space}/u;
const lineBreak = (c) => c === "\r" || c === "\n";
const wordPart = (c) => c && (letter.test(c) || mark.test(c));

export function* tekkenPieces(text) {
    const at = (pos) => pos < text.length ? String.fromCodePoint(text.codePointAt(pos)) : "";
    const isPunct = (c) => c && !space.test(c) && !letter.test(c) && !numeric.test(c);
    function wordEnd(start, requireLower) {
        let i = start, lastBoth = start, c = at(i);
        while (wordPart(c) && !lower.test(c)) {
            i += c.length;
            if (!upper.test(c)) lastBoth = i;
            c = at(i);
        }
        if (!requireLower && i === start) return start;
        const split = i;
        while (wordPart(c) && !upper.test(c)) {
            i += c.length;
            c = at(i);
        }
        return requireLower && i === split ? lastBoth : i;
    }
    for (let pos = 0; pos < text.length;) {
        const start = pos;
        const c = at(pos);
        if (numeric.test(c)) {
            const digits = [];
            while (numeric.test(at(pos))) {
                const digit = at(pos);
                pos += digit.length;
                digits.push(digit);
            }
            // Tekken groups long digit runs starting at their right-hand edge.
            for (let i = 0; i < digits.length;) {
                const count = (digits.length - i - 1) % 3 + 1;
                yield digits.slice(i, i + count).join("");
                i += count;
            }
            continue;
        }
        const prefix = !letter.test(c) && !lineBreak(c);
        for (const requireLower of [true, false]) {
            if (prefix) {
                const end = wordEnd(start + c.length, requireLower);
                if (end > start + c.length) { pos = end; break; }
            }
            if (wordPart(c)) {
                const end = wordEnd(start, requireLower);
                if (end > start) { pos = end; break; }
            }
        }
        if (pos === start) {
            const punct = c === " " ? start + 1 : start;
            if (isPunct(at(punct))) {
                pos = punct;
                while (isPunct(at(pos))) pos += at(pos).length;
                while (lineBreak(at(pos)) || at(pos) === "/") pos++;
            } else if (space.test(c)) {
                let end = start, last = start, lastLine = 0, count = 0;
                for (let ch = at(end); space.test(ch); ch = at(end)) {
                    last = end;
                    end += ch.length;
                    if (lineBreak(ch)) lastLine = end;
                    count++;
                }
                pos = lastLine || (count > 1 && end < text.length ? last : end);
            } else {
                pos += c.length;
            }
        }
        yield text.slice(start, pos);
    }
}

export function createMistralTokenizer(model) {
    const { tokens, specialCount } = model;
    const { vocab, encode, bytes } = createByteBpe(tokens, [], tekkenPieces, specialCount);
    const special = (s) => {
        const id = vocab.get(s);
        if (id === undefined || id >= specialCount) throw new Error(`Missing Mistral control token ${s}.`);
        return id;
    };
    const bos = model.bos ?? special("<s>"), eos = model.eos ?? special("</s>");
    if (bos >= specialCount || eos >= specialCount) throw new Error("Invalid Mistral BOS or EOS token ID.");

    function appendImage(prompt, imageRows, { cols, rows, data, breaks }) {
        const width = model.shape.embedding;
        if (!Number.isSafeInteger(cols) || cols < 1 || !Number.isSafeInteger(rows) || rows < 1 ||
            !(data instanceof Float32Array) || data.length !== rows * cols * width) {
            throw new Error("Invalid Mistral image embedding grid.");
        }
        const id = vocab.get("[IMG]") ?? 10; // Native Tekken fallback.
        if (id >= specialCount) throw new Error("Missing Mistral image control token.");
        const brk = vocab.get("[IMG_BREAK]"), end = vocab.get("[IMG_END]");
        const separators = breaks && brk < specialCount && end < specialCount;
        let offset = 0;
        for (let y = 0; y < rows; y++) {
            for (let x = 0; x < cols; x++, offset += width) {
                imageRows.set(prompt.length, data.subarray(offset, offset + width));
                prompt.push(id);
            }
            if (separators) prompt.push(y + 1 < rows ? brk : end);
        }
    }

    return {
        eos, bytes, encode,
        chat(messages, thinking = false, effort = "high", { images = [], imageRows = new Map() } = {}) {
            if (messages.at(-1)?.role !== "user") throw new Error("A Mistral chat prompt must end in a user message.");
            if (thinking && !["low", "high", "max"].includes(effort)) throw new Error("Invalid Mistral reasoning effort.");
            const output = [bos];
            let settings = false;
            for (const [index, { role, content }] of messages.entries()) {
                if (role === "system") {
                    if (settings) throw new Error("Mistral system text must precede user turns.");
                    if (content) {
                        output.push(special("[SYSTEM_PROMPT]"));
                        encode(content, output);
                        output.push(special("[/SYSTEM_PROMPT]"));
                    }
                } else if (role === "user") {
                    if (!settings && thinking) {
                        output.push(special("[MODEL_SETTINGS]"));
                        encode(`{"reasoning_effort": "${effort}"}`, output);
                        output.push(special("[/MODEL_SETTINGS]"));
                    }
                    settings = true;
                    output.push(special("[INST]"));
                    if (index === messages.length - 1) {
                        for (const image of images) appendImage(output, imageRows, image);
                    }
                    encode(content, output);
                    output.push(special("[/INST]"));
                } else if (role === "assistant") {
                    encode(content, output);
                    output.push(eos);
                } else {
                    throw new Error(`Unsupported Mistral chat role: ${role}.`);
                }
            }
            if (thinking) output.push(special("[THINK]"));
            return output;
        },
    };
}
