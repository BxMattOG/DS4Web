const chars = new TextEncoder();
let remapped = 256;
export const byteSymbols = Array.from({ length: 256 }, (_, byte) => String.fromCharCode(
    (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174 ? byte : remapped++));
const originalBytes = new Map(byteSymbols.map((symbol, byte) => [symbol, byte]));

const alpha = (c) => (c >= 65 && c <= 90) || (c >= 97 && c <= 122);
const digit = (c) => c >= 48 && c <= 57;
const newline = (c) => c === 10 || c === 13;
const space = (c) => c === 32 || (c >= 9 && c <= 13);
const punct = (c) => (c >= 33 && c <= 47) || (c >= 58 && c <= 64) ||
    (c >= 91 && c <= 96) || (c >= 123 && c <= 126);
const cjk = (c) => (c >= 0x4e00 && c <= 0x9fa5) || (c >= 0x3040 && c <= 0x30ff);
const letter = (c) => c >= 128 || alpha(c);

// This follows DS4's JoyAI splitter, including the ASCII punctuation + newline rule.
export function* joyaiPieces(text) {
    const at = (pos) => text.codePointAt(pos);
    const next = (pos) => pos + (at(pos) > 0xffff ? 2 : 1);
    const consume = (pos, test) => {
        while (pos < text.length && test(at(pos))) pos = next(pos);
        return pos;
    };
    for (let pos = 0; pos < text.length;) {
        const start = pos;
        const c = at(pos);
        if (digit(c)) {
            do { pos++; } while (pos < start + 3 && digit(at(pos)));
        } else if (cjk(c)) {
            pos = consume(pos, cjk);
        } else if (punct(c) && alpha(at(pos + 1))) {
            pos = consume(pos + 1, alpha);
        } else if (letter(c)) {
            pos = consume(pos, letter);
        } else if (!newline(c) && !punct(c) && letter(at(pos + 1))) {
            pos = consume(pos + 1, letter);
        } else if (punct(c) || (c === 32 && punct(at(pos + 1)))) {
            pos = consume(consume(pos + Number(c === 32), punct), newline);
        } else if (space(c)) {
            let end = pos;
            let lastNewline = 0;
            while (space(at(end))) {
                if (newline(at(end))) lastNewline = end + 1;
                end++;
            }
            pos = lastNewline ||
                (end > start + 1 && (letter(at(end)) || punct(at(end))) ? end - 1 : end);
        } else {
            pos = next(pos);
        }
        yield text.slice(start, pos);
    }
}

function emitPiece(text, ranks, vocab, output, ranked = null) {
    const symbols = Array.from(chars.encode(text), (byte) => byteSymbols[byte]);
    if (ranked) {
        const id = ranked.get(symbols.join(""));
        if (id !== undefined) {
            output.push(id);
            return;
        }
    }
    const ordinary = ranked ?? vocab;
    for (const token of mergeBpeSymbols(symbols, ranks, ranked)) {
        const id = ordinary.get(token);
        if (id !== undefined) output.push(id);
        else for (const symbol of token) output.push(ordinary.get(symbol));
    }
}

export function* mergeBpeSymbols(symbols, ranks, ranked = null) {
    const next = Int32Array.from(symbols, (_, i) => i + 1);
    const prev = Int32Array.from(symbols, (_, i) => i - 1);
    next[next.length - 1] = -1;
    const heap = [];
    const before = (a, b) => a.rank < b.rank || (a.rank === b.rank && a.index < b.index);
    function rank(i) {
        if (!symbols[i] || next[i] < 0) return undefined;
        const a = symbols[i], b = symbols[next[i]];
        return ranked ? ranked.get(a + b) : ranks.get(`${a} ${b}`);
    }
    function pushPair(index) {
        const r = rank(index);
        if (r === undefined) return;
        const entry = { index, rank: r };
        let at = heap.length;
        while (at > 0) {
            const parent = (at - 1) >> 1;
            if (!before(entry, heap[parent])) break;
            heap[at] = heap[parent];
            at = parent;
        }
        heap[at] = entry;
    }
    function popPair() {
        const first = heap[0];
        const end = heap.pop();
        if (!heap.length) return first;
        let at = 0;
        for (let child = 1; child < heap.length; child = 2 * at + 1) {
            if (child + 1 < heap.length && before(heap[child + 1], heap[child])) child++;
            if (!before(heap[child], end)) break;
            heap[at] = heap[child];
            at = child;
        }
        heap[at] = end;
        return first;
    }
    for (let i = 0; i < symbols.length - 1; i++) pushPair(i);
    while (heap.length) {
        const { index: left, rank: candidate } = popPair();
        if (rank(left) !== candidate) continue;
        const right = next[left];
        symbols[left] += symbols[right];
        symbols[right] = null;
        next[left] = next[right];
        if (next[left] >= 0) prev[next[left]] = left;
        pushPair(prev[left]);
        pushPair(left);
    }
    for (let i = 0; i >= 0 && i < symbols.length; i = next[i]) yield symbols[i];
}

export const flashSpecials = Object.freeze({
    bos: "<\uff5cbegin\u2581of\u2581sentence\uff5c>",
    eos: "<\uff5cend\u2581of\u2581sentence\uff5c>",
    user: "<\uff5cUser\uff5c>",
    assistant: "<\uff5cAssistant\uff5c>",
    think: "<think>",
    noThink: "</think>",
});
export const v41System = "<\uff5cSystem\uff5c>";

export function createByteBpe(tokens, merges, pieces, tokenRankStart = null, tokenRankEnd = tokens.length) {
    const vocab = new Map(tokens.map((text, id) => [text, id]));
    const ranks = new Map(merges.map((pair, rank) => [pair, rank]));
    const ranked = tokenRankStart === null ? null : new Map([...vocab].filter(([, id]) => id >= tokenRankStart && id < tokenRankEnd));
    if (byteSymbols.some((symbol) => !(ranked ?? vocab).has(symbol))) {
        throw new Error("Incomplete byte-level vocabulary.");
    }
    return {
        vocab,
        encode(text, output = []) {
            if (typeof text !== "string" || text.includes("\0")) throw new Error("Expected text without NUL characters.");
            for (const piece of pieces(text)) emitPiece(piece, ranks, vocab, output, ranked);
            return output;
        },
        bytes(id) {
            const token = tokens[id];
            if (token === undefined) throw new RangeError(`Invalid token ID: ${id}`);
            if (token.includes("\uff5c")) return chars.encode(token);
            const bytes = [];
            for (const symbol of token) {
                const byte = originalBytes.get(symbol);
                if (byte !== undefined) bytes.push(byte);
            }
            return Uint8Array.from(bytes);
        },
    };
}

export function createFlashTokenizer(tokens, merges, v41 = false) {
    const { vocab, encode, bytes } = createByteBpe(tokens, merges, joyaiPieces);
    const markers = v41 ? { ...flashSpecials, system: v41System } : flashSpecials;
    const special = Object.fromEntries(Object.entries(markers).map(([key, value]) => {
        const id = vocab.get(value);
        if (id === undefined) throw new Error(`Flash tokenizer special token is missing: ${value}`);
        return [key, id];
    }));
    return {
        eos: special.eos,
        encode,
        bytes,
        chat(messages, thinking = false, level = 75, { images = [], imageRows = new Map(), imageSpans = [] } = {}) {
            if (messages.at(-1)?.role !== "user") throw new Error("A Flash chat prompt must end in a user message.");
            const result = [special.bos];
            if (v41 && (!Number.isInteger(level) || level < 0 || level > 100)) {
                throw new Error("V4.1 reasoning effort must be an integer from 0 to 100.");
            }
            const think = thinking && (!v41 || level !== 0);
            let systemShown = false;
            let turnsSeen = false;
            if (v41 && think) {
                result.push(special.system);
                encode(`Reasoning Effort: ${level} (range 1-100, the higher the value, the more thorough the reasoning)\n\n`, result);
                systemShown = true;
            }
            for (const [i, { role, content }] of messages.entries()) {
                if (role === "user") {
                    turnsSeen = true;
                    result.push(special.user);
                } else if (role === "assistant") {
                    turnsSeen = true;
                    result.push(special.assistant, special.noThink);
                } else if (role === "system") {
                    if (v41 && content && (!systemShown || turnsSeen)) result.push(special.system);
                    if (content) systemShown = true;
                } else {
                    throw new Error(`Unsupported chat role: ${role}`);
                }
                if (i === messages.length - 1) {
                    const imageToken = v41 && images.length ? vocab.get(v41ImageMarker) : null;
                    if (v41 && images.length && imageToken === undefined) throw new Error("V4.1 image token is missing.");
                    for (const { cols, rows, data, sentinels } of images) {
                        const start = result.length;
                        const layout = deepSeekImageLayout(cols, rows, start, v41);
                        const embedding = sentinels?.[deepSeekImageType.start]?.length;
                        if (!embedding || !(data instanceof Float32Array) || data.length !== rows * cols * embedding) {
                            throw new Error("Invalid DeepSeek image embedding grid.");
                        }
                        for (const [type, source] of layout.tokens) {
                            const row = source === undefined ? sentinels[type] :
                                data.subarray(source * embedding, (source + 1) * embedding);
                            if (!(row instanceof Float32Array) || row.length !== embedding) throw new Error("Invalid DeepSeek image sentinel.");
                            imageRows.set(result.length, row);
                            result.push(v41 ? imageToken : tokens.length + type);
                        }
                        imageSpans.push({ start, imageStart: layout.imageStart, end: result.length });
                    }
                }
                encode(content, result);
                if (role === "assistant") result.push(special.eos);
            }
            result.push(special.assistant, think ? special.think : special.noThink);
            return result;
        },
    };
}
import { deepSeekImageLayout, deepSeekImageType, v41ImageMarker } from "./deepseek-vision.js";

