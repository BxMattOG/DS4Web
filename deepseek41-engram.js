import { bf16 } from "./numeric.js";

export const engramWidth = 256;
export const engramRowBytes = engramWidth + engramWidth / 32;
const ngrams = 4;
const heads = 8;
export const engramColumns = (ngrams - 1) * heads;

export function bindEngram(metadata, shape) {
    const get = (key) => metadata.get(`deepseek41.engram.${key}`);
    const tokenMap = get("token_map"), rows = get("rows"), primes = get("primes");
    const multipliers = get("multipliers"), pad = get("pad_id"), vocab = get("compressed_vocab_size");
    const layers = shape.engramLayers.length;
    if (get("encoding") !== "e4m3_e8m0_32_row264" || !Number.isInteger(vocab) || vocab < 1 ||
        vocab > 0x7fffffff || !Number.isInteger(pad) || pad >= vocab ||
        tokenMap?.length !== shape.vocab || tokenMap.some((id) => id >= vocab) ||
        rows?.length !== layers || primes?.length !== layers * engramColumns ||
        multipliers?.length !== layers * ngrams) {
        throw new Error("Invalid V4.1 Engram metadata.");
    }
    const maxMultiplier = 0x7fffffffffffffffn / BigInt(vocab);
    const tables = rows.map((length, i) => {
        const moduli = primes.slice(i * engramColumns, (i + 1) * engramColumns);
        const factors = multipliers.slice(i * ngrams, (i + 1) * ngrams);
        if (moduli.some((prime) => prime < 2) || moduli.reduce((sum, p) => sum + p, 0) !== length ||
            factors.some((factor) => (factor & 1n) === 0n || factor > maxMultiplier)) {
            throw new Error(`Invalid V4.1 Engram layout for block ${shape.engramLayers[i]}.`);
        }
        return { moduli: moduli.map(BigInt), factors };
    });
    return { tokenMap, pad, tables };
}

export function createEngramLookup({ tokenMap, pad, tables }) {
    const previous = [];
    return (token, visual = false) => {
        const mapped = tokenMap[token];
        if (mapped === undefined) throw new RangeError(`Invalid V4.1 Engram token: ${token}.`);
        // DS4 marks image slots dead; subsequent n-grams stop at this boundary.
        if (visual) {
            previous.length = 0;
            return null;
        }
        const ids = [mapped, previous[0] ?? pad, previous[1] ?? pad, previous[2] ?? pad].map(BigInt);
        previous.unshift(mapped);
        if (previous.length === ngrams) previous.pop();
        return tables.map(({ moduli, factors }) => {
            let hash = ids[0] * factors[0];
            let offset = 0;
            const rows = new Uint32Array(engramColumns);
            for (let n = 1; n < ngrams; n++) {
                hash ^= ids[n] * factors[n];
                for (let h = 0; h < heads; h++) {
                    const col = (n - 1) * heads + h;
                    const modulus = moduli[col];
                    rows[col] = offset + Number(hash % modulus);
                    offset += Number(modulus);
                }
            }
            return rows;
        });
    };
}

export async function readEngramRows(table, ids) {
    const bytes = await Promise.all(Array.from(ids, (id) => table.readRows(id, 1)));
    const values = new Float32Array(ids.length * engramWidth);
    for (const [row, data] of bytes.entries()) {
        if (data.length !== engramRowBytes) throw new Error("Truncated V4.1 Engram row.");
        for (let col = 0; col < engramWidth; col++) {
            const code = data[col], e = (code >> 3) & 15, m = code & 7;
            const scale = data[engramWidth + (col >> 5)];
            if ((code & 127) === 127 || scale === 255) throw new Error("Invalid V4.1 Engram FP8 code.");
            const magnitude = e ? (8 + m) * 2 ** (e - 10) : m * 2 ** -9;
            const rounded = bf16((code & 128 ? -magnitude : magnitude) * 2 ** (scale - 127));
            if (!Number.isFinite(rounded)) throw new Error("V4.1 Engram FP8 value overflowed.");
            values[row * engramWidth + col] = rounded;
        }
    }
    return values;
}
