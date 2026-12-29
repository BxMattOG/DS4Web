import { mergeBpeSymbols } from "./flash-tokenizer.js";

const utf8 = new TextEncoder();
const mediaMarkers = {
    image: ["<|image>", "<|image|>", "<image|>"],
    audio: ["<|audio>", "<|audio|>", "<audio|>"],
    video: ["<|image>", "<|video|>", "<image|>"],
};
const bytePiece = (b) => `<0x${b.toString(16).padStart(2, "0").toUpperCase()}>`;

export function createGemmaTokenizer({ tokens, merges, specialIds: [bos, eos, unk], suppressed }) {
    const vocab = new Map(tokens.map((text, id) => [text, id]));
    const ranks = new Map();
    for (const [rank, pair] of merges.entries()) if (!ranks.has(pair)) ranks.set(pair, rank);
    const marker = (piece) => {
        const id = vocab.get(piece);
        if (id === undefined) throw new Error(`Missing Gemma special token ${piece}.`);
        return id;
    };
    const start = marker("<|turn>"), end = marker("<turn|>"), think = marker("<|think|>");
    const channel = marker("<|channel>"), endChannel = marker("<channel|>");
    const byteIds = Array.from({ length: 256 }, (_, i) => vocab.get(bytePiece(i)) ?? unk);
    function encode(text, output = []) {
        if (typeof text !== "string" || text.includes("\0")) throw new Error("Expected Gemma text without NUL characters.");
        for (const part of text.replaceAll(" ", "\u2581").matchAll(/\n+|[^\n]+/g)) {
            for (const piece of mergeBpeSymbols([...part[0]], ranks)) {
                const id = vocab.get(piece);
                if (id !== undefined) output.push(id);
                else for (const byte of utf8.encode(piece)) output.push(byteIds[byte]);
            }
        }
        return output;
    }
    function chat(messages, thinking, media = [], { keepEmptyThought = false } = {}) {
        if (!Array.isArray(messages)) throw new Error("Expected Gemma chat messages.");
        const ids = [bos], embeddings = new Map(), visionEnds = new Map();
        const add = (text) => encode(text, ids);
        function emptyThought() {
            ids.push(channel);
            add("thought\n");
            ids.push(endChannel);
        }
        const isSystem = (role) => role === "system" || role === "developer";
        const system = isSystem(messages[0]?.role) ? messages[0] : null;
        if (thinking || system) {
            ids.push(start);
            add("system\n");
            if (thinking) {
                ids.push(think);
                add("\n");
            }
            if (system) add(system.content.trim());
            ids.push(end);
            add("\n");
        }
        const turns = system ? messages.slice(1) : messages;
        const lastUser = turns.findLastIndex(({ role }) => role === "user");
        if (lastUser < 0) throw new Error("Gemma chat requires a user message.");
        function mediaRows({ kind, rows, timestamp }, index) {
            const codes = mediaMarkers[kind];
            if (!codes || !rows.length) throw new Error("Invalid Gemma media embeddings.");
            if (kind === "video") {
                if (!Number.isFinite(timestamp) || timestamp < 0) throw new Error("Invalid Gemma video timestamp.");
                add(media[index - 1]?.kind === "video" ? " " : "\n");
                const seconds = Math.floor(timestamp);
                add(`${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")} `);
            }
            ids.push(marker(codes[0]));
            const first = ids.length, slot = marker(codes[1]);
            for (const row of rows) {
                embeddings.set(ids.length, row);
                ids.push(slot);
            }
            if (kind !== "audio") visionEnds.set(first, ids.length);
            ids.push(marker(codes[2]));
        }
        for (const [i, { role, content }] of turns.entries()) {
            if (!["user", "assistant"].includes(role) || typeof content !== "string") {
                throw new Error("Gemma chat supports an initial system message and text user/assistant turns.");
            }
            if (role !== "assistant" || turns[i - 1]?.role !== role) {
                ids.push(start);
                add((role === "assistant" ? "model" : role) + "\n");
                // Recreate only the empty control sequence, never a previous thought.
                if (keepEmptyThought && !thinking && role === "assistant") emptyThought();
            }
            const text = role === "assistant" ? content.replace(/<\|channel>[\s\S]*?<channel\|>/g, "").trim() : content.trim();
            add(text);
            if (i === lastUser) media.forEach(mediaRows);
            if (role !== "assistant" || turns[i + 1]?.role !== role) {
                ids.push(end);
                add("\n");
            }
        }
        ids.push(start);
        add("model\n");
        const replyStart = ids.length;
        if (!thinking) emptyThought();
        return { ids, embeddings, visionEnds, replyStart };
    }
    return {
        encode, chat, stop: (id) => id === eos || id === end, suppressed,
        bytes(id) {
            const piece = tokens[id];
            if (piece === undefined) throw new RangeError(`Invalid Gemma token ID: ${id}`);
            const byte = /^<0x([0-9A-F]{2})>$/.exec(piece);
            return byte ? Uint8Array.of(parseInt(byte[1], 16)) : utf8.encode(piece.replaceAll("\u2581", " "));
        },
    };
}
