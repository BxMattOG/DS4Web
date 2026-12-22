import { BF16, F32, IQ2_XXS, MXFP4, Q2_K, Q4_0, Q4_K, Q5_K, Q6_K, Q8_0 } from "./flash-kernels.js";
import { bindWeights, weightLayout } from "./weight-layout.js";

export const glmFullShape = Object.freeze({
    family: "glm", arch: "glm-dsa", layers: 78, draft: 1, embedding: 6144, vocab: 154880,
    heads: 64, keyWidth: 256, valueWidth: 256, rotary: 64, qRank: 2048, kvRank: 512,
    indexHeads: 32, indexWidth: 128, indexTopK: 2048,
    experts: 256, selected: 8, hidden: 2048, dense: 12288, denseLayers: 3,
});
export const glmFlashShape = Object.freeze({
    ...glmFullShape, arch: "glm5-next", layers: 45, embedding: 4096, rotary: 0, qRank: 1536,
    experts: 288, kdaHeads: 64, kdaWidth: 128, pool: 4,
});
const denseTypes = [BF16, Q4_0, Q4_K];
const routedTypes = [IQ2_XXS, Q2_K, Q4_K, Q5_K, Q6_K, MXFP4];

export function isKda(shape, layer) {
    return shape.arch === "glm5-next" && layer % 4 !== 3;
}

export function glmHasIndexer(shape, layer) {
    return shape.arch === "glm5-next" ? !isKda(shape, layer) :
        layer < shape.denseLayers || (layer >= 6 && (layer - 6) % 4 === 0);
}

const D = (dims) => [Q8_0, ...dims];
const F = (dims) => [F32, ...dims];

export function glmLayouts(shape) {
    const { embedding: e, heads, keyWidth, valueWidth, rotary, qRank, kvRank, indexHeads, indexWidth,
        experts, hidden, dense, vocab, kdaHeads, kdaWidth } = shape;
    const flash = shape.arch === "glm5-next";
    const p = kdaHeads * kdaWidth;
    function layouts(specs, prefix = "") {
        return Object.entries(specs).map(([id, [type, ...dims]]) => {
            const bias = id === "exp_probs_b" || id === "indexer.k_norm_b";
            const tensorId = id === "indexer.k_norm_b" ? "indexer.k_norm" : id;
            const types = id.endsWith("_exps")
                ? routedTypes.filter((v) => v !== type && (v !== Q6_K || id === "ffn_down_exps"))
                : type === Q8_0 ? denseTypes : [];
            return weightLayout(id, `${prefix}${tensorId}.${bias ? "bias" : "weight"}`, type, dims, false, types);
        });
    }
    const head = layouts({ token_embd: D([e, vocab]), output_norm: F([e]), output: D([e, vocab]) });
    const layers = Array.from({ length: shape.layers }, (_, i) => layouts({
        attn_norm: F([e]), ffn_norm: F([e]),
        ...(flash ? {
            hc_attn_fn: [BF16, 4 * e, 24], hc_attn_scale: F([3]), hc_attn_base: F([24]),
            hc_ffn_fn: [BF16, 4 * e, 24], hc_ffn_scale: F([3]), hc_ffn_base: F([24]),
        } : {}),
        ...(isKda(shape, i) ? {
            kda_q: D([e, p]), kda_k: D([e, p]), kda_v: D([e, p]),
            kda_q_conv: F([4, 1, p]), kda_k_conv: F([4, 1, p]), kda_v_conv: F([4, 1, p]),
            kda_f_a: D([e, kdaWidth]), kda_f_b: D([kdaWidth, p]),
            kda_dt_bias: F([p]), kda_a_log: F([kdaHeads]), kda_beta: D([e, kdaHeads]),
            kda_g_a: D([e, kdaWidth]), kda_g_b: D([kdaWidth, p]),
            kda_o_norm: F([kdaWidth]), kda_output: D([p, e]),
        } : {
            attn_q_a: D([e, qRank]), attn_q_a_norm: F([qRank]), attn_q_b: D([qRank, heads * keyWidth]),
            attn_kv_a_mqa: D([e, kvRank + rotary]), attn_kv_a_norm: F([kvRank]),
            attn_k_b: D([keyWidth - rotary, kvRank, heads]), attn_v_b: D([kvRank, valueWidth, heads]),
            attn_output: D([heads * valueWidth, e]),
            ...(glmHasIndexer(shape, i) ? {
                "indexer.attn_q_b": D([qRank, indexHeads * indexWidth]),
                "indexer.attn_k": D([e, indexWidth]), "indexer.k_norm": F([indexWidth]),
                "indexer.k_norm_b": F([indexWidth]), "indexer.proj": flash ? D([e, indexHeads]) : F([e, indexHeads]),
                ...(flash ? {
                    "indexer.pool_ape": [BF16, indexWidth, shape.pool],
                    "indexer.pool_gate": [BF16, e, indexWidth],
                } : {}),
            } : {}),
        }),
        ...(i < shape.denseLayers ? {
            ffn_gate: D([e, dense]), ffn_up: D([e, dense]), ffn_down: D([dense, e]),
        } : {
            ffn_gate_inp: F([e, experts]), exp_probs_b: F([experts]),
            ffn_gate_exps: [IQ2_XXS, e, hidden, experts], ffn_up_exps: [IQ2_XXS, e, hidden, experts],
            ffn_down_exps: [Q2_K, hidden, e, experts],
            ffn_gate_shexp: D([e, hidden]), ffn_up_shexp: D([e, hidden]), ffn_down_shexp: D([hidden, e]),
        }),
    }, `blk.${i}.`));
    return { head, layers };
}

export const glmMetadata = {
    "general.name": "text",
    "glm-dsa.block_count": "integer",
    "glm-dsa.context_length": "integer",
    "glm-dsa.nextn_predict_layers": "integer",
    "glm5-next.block_count": "integer",
    "glm5-next.trunk_block_count": "integer",
    "glm5-next.context_length": "integer",
    "glm5-next.nextn_predict_layers": "integer",
    "glm5-next.layer_types": { items: "integer", limit: 46 },
    "tokenizer.ggml.bos_token_id": "integer",
    "tokenizer.ggml.eos_token_id": "integer",
};

export function detectGlmShape(metadata, testShape) {
    const arch = metadata.get("general.architecture");
    if (arch !== "glm-dsa" && arch !== "glm5-next") return null;
    const shape = testShape ?? (arch === "glm5-next" ? glmFlashShape : glmFullShape);
    const blockCount = shape.layers + shape.draft;
    if (shape.arch !== arch || metadata.get(`${arch}.block_count`) !== blockCount ||
        metadata.get(`${arch}.nextn_predict_layers`) !== shape.draft) {
        throw new Error("Unsupported GLM checkpoint layer count or MTP layout.");
    }
    if (arch === "glm5-next") {
        const types = metadata.get(`${arch}.layer_types`);
        if (metadata.get(`${arch}.trunk_block_count`) !== shape.layers || types?.length !== blockCount ||
            types.some((type, i) => type !== (i < shape.layers && isKda(shape, i) ? 0 : 1))) {
            throw new Error("Unsupported GLM 5.3 Flash KDA/DSA layer schedule.");
        }
    }
    return shape;
}

export function bindGlm(metadata, tensors, shape, layouts) {
    const context = metadata.get(`${shape.arch}.context_length`);
    const tokens = metadata.get("tokenizer.ggml.tokens");
    const merges = metadata.get("tokenizer.ggml.merges");
    if (!context || tokens?.length !== shape.vocab || !merges || metadata.get("tokenizer.ggml.pre") !== "glm4") {
        throw new Error("Missing GLM context or ChatGLM4 tokenizer metadata.");
    }
    const layers = layouts.layers.map((specs, i) => bindWeights(tensors, specs, `GLM block ${i}`));
    const quants = new Set();
    const types = new Map([[IQ2_XXS, "IQ2_XXS"], [Q2_K, "Q2_K"], [Q4_K, "Q4_K"],
        [Q5_K, "Q5_K"], [Q6_K, "Q6_K"], [MXFP4, "MXFP4"]]);
    for (let i = shape.denseLayers; i < layers.length; i++) {
        const layer = layers[i];
        const gate = layer.tensor("ffn_gate_exps").type;
        if (gate !== layer.tensor("ffn_up_exps").type) throw new Error(`GLM block ${i} has mismatched gate/up quantization.`);
        quants.add(types.get(gate));
        quants.add(types.get(layer.tensor("ffn_down_exps").type));
    }
    const name = shape.arch === "glm5-next" ? "GLM 5.3 Flash" :
        /5[.-]3/.test(metadata.get("general.name") ?? "") ? "GLM 5.3" : "GLM 5.2";
    return { name, quantization: [...quants].join(" + "), shape, context, tokens, merges, layers,
        bos: metadata.get("tokenizer.ggml.bos_token_id"), eos: metadata.get("tokenizer.ggml.eos_token_id"),
        head: bindWeights(tensors, layouts.head, "GLM output head") };
}
