import { readGguf } from "./gguf.js";
import { BF16, F16, F32, Q4_0, Q8_0 } from "./flash-kernels.js";
import { bindWeights, weightLayout } from "./weight-layout.js";

export const gemmaName = "Gemma 4 12B Unified";
export const gemmaModelId = "gemma-4-12b-it";
export const gemmaShape = Object.freeze({
    family: "gemma4", layers: 48, embedding: 3840, hidden: 15360, heads: 16, vocab: 262144, context: 262144,
    widths: [512, 256], kvHeads: [1, 8], theta: [1_000_000, 10_000], window: 1024, epsilon: Math.fround(1e-6),
    softcap: 30, sliding: Object.freeze(Array.from({ length: 48 }, (_, i) => i % 6 !== 5)),
});
export const gemmaAssistantShape = Object.freeze({
    ...gemmaShape, layers: 4, embedding: 1024, hidden: 8192, softcap: 0,
    sliding: Object.freeze([true, true, true, false]), targetWidth: gemmaShape.embedding,
});
const targetArch = "gemma4", assistantArch = "gemma4-assistant";

export function gemmaHparams(shape, assistant = false) {
    return {
        "block_count": shape.layers, "embedding_length": shape.embedding,
        "feed_forward_length": shape.hidden, "context_length": shape.context,
        "attention.head_count": shape.heads, "attention.head_count_kv": shape.sliding.map((s) => shape.kvHeads[+s]),
        "attention.sliding_window_pattern": shape.sliding, "attention.sliding_window": shape.window,
        "attention.key_length": shape.widths[0], "attention.value_length": shape.widths[0],
        "attention.key_length_swa": shape.widths[1], "attention.value_length_swa": shape.widths[1],
        "attention.layer_norm_rms_epsilon": shape.epsilon,
        "attention.shared_kv_layers": assistant ? shape.layers : 0, "embedding_length_per_layer_input": 0,
        "rope.dimension_count": shape.widths[0], "rope.dimension_count_swa": shape.widths[1],
        "rope.freq_base": shape.theta[0], "rope.freq_base_swa": shape.theta[1],
        "expert_count": 0,
        ...(assistant ? { "embedding_length_out": shape.targetWidth, "nextn_predict_layers": shape.layers } :
            { "final_logit_softcapping": shape.softcap }),
    };
}

const tokenizerMetadata = { "tokenizer.ggml.model": "text", "tokenizer.ggml.bos_token_id": "integer",
    "tokenizer.ggml.eos_token_id": "integer", "tokenizer.ggml.unknown_token_id": "integer",
    "tokenizer.ggml.add_space_prefix": "boolean", "tokenizer.ggml.add_bos_token": "boolean",
    "tokenizer.ggml.suppress_tokens": { items: "integer", limit: 4096 } };

function metadataSpec(assistant) {
    const arch = assistant ? assistantArch : targetArch;
    const params = Object.entries(gemmaHparams(assistant ? gemmaAssistantShape : gemmaShape, assistant));
    return {
        ...tokenizerMetadata,
        ...Object.fromEntries(params.map(([key, value]) => [`${arch}.${key}`, Array.isArray(value)
            ? { items: typeof value[0] === "boolean" ? "boolean" : "integer", limit: 64 }
            : (key.includes("freq_base") || key.endsWith("epsilon") || key.includes("softcapping") ? "float" : "integer")])),
    };
}
export const gemmaMetadata = metadataSpec(false);

function checkShape(metadata, shape, assistant) {
    const arch = assistant ? assistantArch : targetArch;
    for (const [key, expected] of Object.entries(gemmaHparams(shape, assistant))) {
        const actual = metadata.get(`${arch}.${key}`) ?? (key === "expert_count" ? 0 : undefined);
        if (Array.isArray(expected)
            ? expected.length !== actual?.length || expected.some((v, i) => v !== actual[i])
            : expected !== actual) {
            throw new Error(`Expected the ${gemmaName}${assistant ? " assistant" : ""} GGUF: different ${arch}.${key}.`);
        }
    }
    if (metadata.get("tokenizer.ggml.model") !== targetArch || metadata.get("tokenizer.ggml.add_space_prefix") !== false ||
        metadata.get("tokenizer.ggml.add_bos_token") !== true) throw new Error("Unsupported Gemma 4 tokenizer metadata.");
    return shape;
}

export function detectGemmaShape(metadata, testShape) {
    if (metadata.get("general.architecture") !== targetArch) return null;
    return checkShape(metadata, testShape ?? gemmaShape, false);
}

const matrix = (id, name, dims, optional = false) => weightLayout(id, name, F32, dims, optional,
    [BF16, F16, ...(dims[0] % 32 === 0 ? [Q4_0, Q8_0] : [])]);
const vector = (id, name, length) => weightLayout(id, name, F32, [length]);

export function gemmaLayouts(shape, assistant = false) {
    const { embedding: e, hidden, widths, vocab, heads, kvHeads, targetWidth } = shape;
    const head = [
        matrix("token_embd", "token_embd.weight", [e, vocab]),
        ...(!assistant ? [matrix("output", "output.weight", [e, vocab], true)] : [
            matrix("pre", "nextn.pre_projection.weight", [targetWidth * 2, e]),
            matrix("post", "nextn.post_projection.weight", [e, targetWidth]),
        ]),
        vector("output_norm", "output_norm.weight", e),
        vector("rope_freqs", "rope_freqs.weight", widths[0] / 2),
    ];
    const layers = shape.sliding.map((sliding, index) => {
        const d = widths[+sliding], kv = d * kvHeads[+sliding];
        const specs = {
            attn_norm: [e], attn_q: [e, d * heads], attn_q_norm: [d], attn_output: [d * heads, e],
            post_attention_norm: [e], ffn_norm: [e], ffn_gate: [e, hidden], ffn_up: [e, hidden],
            ffn_down: [hidden, e], post_ffw_norm: [e], layer_output_scale: [1],
            ...(!assistant ? { attn_k: [e, kv], attn_k_norm: [d], ...(sliding ? { attn_v: [e, kv] } : {}) } : {}),
        };
        return Object.entries(specs).map(([id, dims]) => {
            const name = `blk.${index}.${id}.weight`;
            return dims.length === 1 ? vector(id, name, dims[0]) : matrix(id, name, dims);
        });
    });
    return { head, layers };
}

export function bindGemma(metadata, tensors, shape, layouts, assistant = false) {
    const tokens = metadata.get("tokenizer.ggml.tokens");
    const merges = metadata.get("tokenizer.ggml.merges");
    const specialIds = ["bos", "eos", "unknown"].map((k) => metadata.get(`tokenizer.ggml.${k}_token_id`));
    const suppressed = metadata.get("tokenizer.ggml.suppress_tokens") ?? [];
    if (tokens?.length !== shape.vocab || (!assistant && !merges?.length) ||
        specialIds.some((id, i) => tokens[id] !== ["<bos>", "<eos>", "<unk>"][i]) || suppressed.some((id) => id >= shape.vocab)) {
        throw new Error("Incomplete Gemma 4 tokenizer tables.");
    }
    const type = tensors.get("blk.0.ffn_up.weight").type;
    const quantization = ({ [BF16]: "BF16", [F16]: "F16", [F32]: "F32", [Q4_0]: "Q4_0", [Q8_0]: "Q8_0" })[type];
    return {
        shape, tokens, merges, suppressed, specialIds, context: shape.context, name: gemmaName, quantization,
        head: bindWeights(tensors, layouts.head, assistant ? "Gemma assistant head" : "Gemma head"),
        tied: !tensors.has("output.weight"),
        layers: layouts.layers.map((specs, i) => bindWeights(tensors, specs, `Gemma block ${i}`)),
    };
}

export async function loadGemmaAssistant(file, target, testShape) {
    if (target.shape.family !== "gemma4") throw new Error("The Gemma assistant requires Gemma 4 12B target weights.");
    const shape = testShape ?? gemmaAssistantShape, layouts = gemmaLayouts(shape, true);
    const { metadata, tensors } = await readGguf(file, (meta) => {
        if (meta.get("general.architecture") !== assistantArch) throw new Error("Select the Gemma 4 12B MTP assistant GGUF.");
        checkShape(meta, shape, true);
        return [...layouts.head, ...layouts.layers.flat()];
    }, { ...metadataSpec(true), "general.architecture": "text",
        "tokenizer.ggml.tokens": { items: "text", limit: shape.vocab } });
    const model = bindGemma(metadata, tensors, shape, layouts, true);
    if (model.tokens.some((token, i) => target.tokens[i] !== token)) throw new Error("Gemma MTP tokenizer differs from the target.");
    return model;
}
