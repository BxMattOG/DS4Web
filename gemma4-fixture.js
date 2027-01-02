import { packedWeights, fixtureGguf, fixtureRandom } from "./flash-fixture.js";
import { BF16, F32, Q4_0, Q8_0, flashRowBytes } from "./flash-kernels.js";
import { gemmaMediaLayouts, gemmaMediaMetadata } from "./gemma4-media.js";
import { gemmaHparams, gemmaLayouts, gemmaShape } from "./gemma4-weights.js";

function scalar(bytes, set, n) {
    const array = new Uint8Array(bytes);
    new DataView(array.buffer)[set](0, n, true);
    return array;
}

const u32 = (n) => scalar(4, "setUint32", n);
const u64 = (n) => scalar(8, "setBigUint64", BigInt(n));
const encoder = new TextEncoder();
function rawText(string) {
    const bytes = encoder.encode(string);
    return [u64(bytes.length), bytes];
}
function itemType(key, value) {
    return typeof value === "string" ? 8 : typeof value === "boolean" ? 7 :
        key.includes("freq_base") || key.endsWith("epsilon") || key.includes("softcapping") ? 6 : 4;
}
function item(type, value) {
    if (type === 8) return rawText(value);
    if (type === 7) return [Uint8Array.of(+value)];
    if (type === 6) return [scalar(4, "setFloat32", value)];
    return [u32(value)];
}
function meta(key, value) {
    const type = itemType(key, Array.isArray(value) ? value[0] : value);
    const bytes = Array.isArray(value)
        ? [...rawText(key), u32(9), u32(type), u64(value.length), ...value.flatMap((v) => item(type, v))]
        : [...rawText(key), u32(type), ...item(type, value)];
    const out = new Uint8Array(bytes.reduce((sum, chunk) => sum + chunk.length, 0));
    let offset = 0;
    for (const chunk of bytes) { out.set(chunk, offset); offset += chunk.length; }
    return out;
}

export function makeGemmaFixture({ badShape = false, fullDepth = false, hidden = 64 } = {}) {
    const tokens = ["<pad>", "<eos>", "<bos>", "<unk>", "<|turn>", "<turn|>", "<|think|>", "<|channel>", "<channel|>",
        "<|image>", "<image|>", "<|audio>", "<audio|>", "<|image|>", "<|audio|>", "<|video|>",
        ...Array.from({ length: 256 }, (_, i) => `<0x${i.toString(16).toUpperCase().padStart(2, "0")}>`),
        "\u2581", "\n", "\n\n", ...Array.from({ length: 94 }, (_, i) => String.fromCharCode(i + 33)), "he", "hel", "hell", "hello"];
    const sliding = fullDepth ? gemmaShape.sliding : [true, false];
    const shape = { ...gemmaShape, embedding: 32, hidden, layers: sliding.length, heads: 4, widths: [16, 8], kvHeads: [1, 2],
        window: 8, context: 512, sliding, vocab: tokens.length };
    const assistantShape = { ...shape, embedding: 16, hidden: 32, softcap: 0, targetWidth: shape.embedding };
    const mediaShape = { patch: 3, pos: 16, audio: 32, embedding: shape.embedding, epsilon: shape.epsilon };
    const random = fixtureRandom(), typed = (spec, type) => ({ ...spec, type, stride: flashRowBytes(type, spec.dims[0]) });
    function make(assistant) {
        const arch = assistant ? "gemma4-assistant" : "gemma4", dims = assistant ? assistantShape : shape;
        const params = gemmaHparams(dims, assistant);
        if (badShape && !assistant) params["attention.sliding_window_pattern"] = [false, true];
        const metadata = [
            meta("general.architecture", arch),
            ...Object.entries(params).map(([key, value]) => meta(`${arch}.${key}`, value)),
            meta("tokenizer.ggml.model", "gemma4"),
            meta("tokenizer.ggml.tokens", tokens),
            meta("tokenizer.ggml.merges", ["h e", "he l", "hel l", "hell o", "\n \n"]),
            meta("tokenizer.ggml.bos_token_id", 2), meta("tokenizer.ggml.eos_token_id", 1), meta("tokenizer.ggml.unknown_token_id", 3),
            meta("tokenizer.ggml.add_bos_token", true), meta("tokenizer.ggml.add_space_prefix", false),
            ...(!assistant ? [meta("tokenizer.ggml.suppress_tokens", [10, 12])] : []),
        ];
        const { head, layers } = gemmaLayouts(dims, assistant);
        const layouts = [...head, ...layers.flat()].filter(({ id }) => id !== "output")
            .map((spec) => spec.dims.length > 1 && spec.dims[0] % 32 === 0
                ? typed(spec, !assistant && spec.id === "token_embd" ? Q8_0 : Q4_0) : spec);
        const weights = layouts.map((spec) => spec.id === "rope_freqs"
            ? new Uint8Array(Float32Array.from({ length: spec.dims[0] }, (_, i) => i < 2 ? 1 : 1e12).buffer)
            : packedWeights(spec, random));
        return fixtureGguf(layouts, weights, metadata);
    }
    const sidecar = gemmaMediaLayouts(mediaShape, true, true);
    const image = { width: 6, height: 3, rgba: Uint8ClampedArray.from({ length: 6 * 3 * 4 },
        (_, i) => i % 4 === 3 ? 255 : i * 67 % 256) };
    const audio = Float32Array.from({ length: 50 }, (_, i) => Math.cos(i * 0.34) * 0.5);
    return { file: make(false), assistantFile: make(true), shape, assistantShape, mediaShape, image, audio,
        mediaFile: fixtureGguf(sidecar, sidecar.map((spec) => packedWeights(spec, random)),
            Object.entries(gemmaMediaMetadata(mediaShape)).map(([key, value]) => meta(key, value))) };
}

// Independent projection used only by the reduced CPU/GPU diagnostic.
export async function gemmaScalarProjection(tensor, rows) {
    const data = await tensor.readRows(0, tensor.rows);
    const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
    const bytes = flashRowBytes(tensor.type, tensor.columns);
    const floatFromBits = new Float32Array(1), bits = new Uint32Array(floatFromBits.buffer);
    function weight(row, i) {
        const at = row * bytes;
        if (tensor.type === F32) return view.getFloat32(at + 4 * i, true);
        if (tensor.type === BF16) {
            bits[0] = view.getUint16(at + 2 * i, true) << 16;
            return floatFromBits[0];
        }
        if (tensor.type !== Q4_0 && tensor.type !== Q8_0) throw new Error("Unsupported scalar fixture type.");
        const block = at + Math.floor(i / 32) * (tensor.type === Q4_0 ? 18 : 34);
        const value = view.getUint16(block, true);
        const exp = (value >>> 10) & 31;
        const scale = (1 - 2 * (value >>> 15)) * (exp
            ? 2 ** (exp - 25) * (1024 + (value & 1023)) : 2 ** -24 * (value & 1023));
        const quant = tensor.type === Q8_0 ? view.getInt8(block + 2 + i % 32)
            : ((data[block + 2 + i % 16] >> (i % 32 < 16 ? 0 : 4)) & 15) - 8;
        return scale * quant;
    }
    return rows.map((row) => Float32Array.from({ length: tensor.rows }, (_, r) => {
        let sum = 0;
        for (let i = 0; i < tensor.columns; i++) sum += row[i] * weight(r, i);
        return sum;
    }));
}
