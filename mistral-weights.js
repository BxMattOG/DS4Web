import { BF16, F16, F32, IQ2_XXS, MXFP4, Q2_K, Q8_0 } from "./flash-kernels.js";
import { bindWeights, weightLayout } from "./weight-layout.js";

const nano = {
    family: "mistral5", variant: "nano", name: "Mistral 5 Nano", layers: 44, embedding: 3072, heads: 16,
    kvHeads: 1, width: 256, hidden: 4096, dense: 12288, vocab: 262144, experts: 512, selected: 10, streams: 3,
};
const flash = {
    ...nano, variant: "flash", name: "Mistral 5 Flash", layers: 56, embedding: 5632, heads: 32,
    hidden: 7168, dense: 22528,
};
const shapeForEmbedding = new Map([[nano.embedding, nano], [flash.embedding, flash]]);
const keys = {
    layers: "block_count", embedding: "embedding_length", dense: "feed_forward_length",
    heads: "attention.head_count", kvHeads: "attention.head_count_kv", width: "attention.key_length",
    valueWidth: "attention.value_length", streams: "wide_residual.count",
    qkHeads: "gdp.qk_head_count", valueHeads: "gdp.v_head_count",
    qkWidth: "gdp.qk_head_dim", valueHeadWidth: "gdp.v_head_dim",
    conv: "gdp.conv_kernel", householder: "gdp.num_householder",
    experts: "expert_count", selected: "expert_used_count", shared: "expert_shared_count",
    hidden: "expert_feed_forward_length", latent: "expert_latent_dim", context: "context_length",
    indexHeads: "dsa.head_count", indexWidth: "dsa.head_dim", indexTopK: "dsa.top_k",
};
const floats = {
    epsilon: "attention.layer_norm_rms_epsilon", forget: "wide_residual.max_forget",
    lowerBound: "gdp.decay_lower_bound", routedScale: "expert_weight_scale", clamp: "squared_relu_tanh_clamp_scale",
};

export const mistralMetadata = {
    ...Object.fromEntries(Object.values(keys).map((key) => [`mistral5.${key}`, "integer"])),
    ...Object.fromEntries(Object.values(floats).map((key) => [`mistral5.${key}`, "float"])),
    "mistral5.hybrid_layer_pattern": "text",
    "mistral5.router_bias_space": "text",
    "mistral5.nextn_predict_layers": "integer",
    "tokenizer.ggml.tekken_special_count": "integer",
};

export function mistralBlocks(pattern) {
    if (typeof pattern !== "string" || !/^(?:[-]|[M*]E?)+$/.test(pattern)) {
        throw new Error("Invalid Mistral 5 hybrid layer pattern.");
    }
    return pattern.match(/[-]|[M*]E?/g);
}

export function detectMistralShape(metadata, testShape) {
    if (metadata.get("general.architecture") !== "mistral5") return null;
    const get = (key) => metadata.get(`mistral5.${key}`);
    const actual = Object.fromEntries(Object.entries(keys).map(([field, key]) => [field, get(key)]));
    const expected = testShape ?? shapeForEmbedding.get(actual.embedding);
    if (!expected || expected.family !== "mistral5" ||
        ["layers", "embedding", "heads", "kvHeads", "width", "streams", "dense", "hidden", "experts", "selected"]
            .some((field) => expected[field] !== actual[field]) || actual.valueWidth !== actual.width ||
        actual.shared !== 1 || actual.heads % actual.kvHeads !== 0 || actual.kvHeads !== 1) {
        throw new Error("Unexpected Mistral 5 model shape.");
    }
    const blocks = mistralBlocks(get("hybrid_layer_pattern"));
    if (blocks.length !== actual.layers) throw new Error("Mistral 5 hybrid layer pattern disagrees with block count.");
    for (const field of ["qkHeads", "valueHeads", "qkWidth", "valueHeadWidth", "conv", "householder", "latent", "context"]) {
        if (!(actual[field] > 0)) throw new Error(`Invalid Mistral 5 ${field}.`);
    }
    const { qkHeads, valueHeads, qkWidth, valueHeadWidth, conv, householder, latent } = actual;
    if (valueHeads % qkHeads || valueHeads > 128 || qkWidth > 256 || valueHeadWidth > 256 ||
        conv > 16 || householder > 8 || latent > actual.embedding) {
        throw new Error("Unsupported Mistral 5 recurrent or expert dimensions.");
    }
    actual.indexHeads ??= 0;
    actual.indexWidth ??= 0;
    actual.indexTopK ??= 0;
    if (actual.indexHeads && (!(actual.indexWidth > 0 && actual.indexWidth <= 256) ||
        !(actual.indexTopK > 0 && actual.indexTopK <= actual.context) || actual.indexHeads > 128)) {
        throw new Error("Invalid Mistral 5 sparse attention configuration.");
    }
    const scalar = Object.fromEntries(Object.entries(floats).map(([field, key]) => [field, get(key)]));
    const biasSpace = get("router_bias_space");
    if (Object.values(scalar).some((number) => !Number.isFinite(number)) || scalar.epsilon <= 0 ||
        scalar.forget < 0 || scalar.forget > 1 || scalar.clamp < 0 || scalar.routedScale <= 0 ||
        (biasSpace !== "score" && biasSpace !== "logit")) {
        throw new Error("Invalid Mistral 5 normalization or routing metadata.");
    }
    return { ...expected, ...actual, ...scalar, blocks, biasSpace, nextn: get("nextn_predict_layers") ?? 0 };
}

const F = (...dims) => [F32, ...dims];
const D = (...dims) => [Q8_0, ...dims];

function layouts(specs, prefix = "", optional = false) {
    return Object.entries(specs).map(([id, [type, ...dims]]) => {
        const suffix = id === "ffn_exp_probs_b" ? "" : id.endsWith("_bias") && id.startsWith("idx_") ? ".bias" : ".weight";
        const tensorId = suffix === ".bias" ? id.slice(0, -5) : id;
        const types = id.endsWith("_exps") ? [F32, F16, BF16, MXFP4, Q2_K, IQ2_XXS].filter(
            (t) => dims[0] % 256 === 0 || (t !== Q2_K && t !== IQ2_XXS)) :
            type === Q8_0 ? [F32, F16, BF16] : [];
        return weightLayout(id, `${prefix}${tensorId}${suffix}`, type, dims, optional, types);
    });
}

const attention = ({ embedding: e, heads, width, kvHeads }) => ({
    attn_q: D(e, heads * width), attn_k: D(e, kvHeads * width), attn_v: D(e, kvHeads * width),
    attn_output: D(heads * width, e),
});
const indexer = ({ embedding: e, indexHeads, indexWidth }) => indexHeads ? {
    idx_q_norm: F(e), idx_q_norm_bias: F(e), idx_wq_b: D(e, indexHeads * indexWidth),
    idx_wk: D(e, indexWidth), idx_k_norm: F(indexWidth), idx_k_norm_bias: F(indexWidth),
    idx_weights: D(e, indexHeads),
} : {};
const denseFfn = ({ embedding: e, dense }) => ({ ffn_up: D(e, dense), ffn_down: D(dense, e) });
const moe = ({ embedding: e, experts, latent, hidden }) => ({
    ffn_gate_inp: D(e, experts), ffn_exp_probs_b: F(experts),
    moe_down_proj: D(e, latent), moe_up_norm: F(latent), moe_up_proj: D(latent, e),
    ffn_up_exps: D(latent, hidden, experts), ffn_down_exps: D(hidden, latent, experts),
    ffn_up_shexp: D(e, hidden), ffn_down_shexp: D(hidden, e),
});

export function mistralMtpLayouts(shape) {
    const { embedding: e } = shape;
    const draft = (specs, optional = true) => layouts(specs, "mtp.", optional);
    return {
        base: draft({ enorm: F(e), hnorm: F(e), eh_proj: D(2 * e, e), ffn_norm: F(e), shared_head_norm: F(e) }, false),
        attention: draft({ attn_norm: F(e), ...attention(shape) }),
        indexer: draft(indexer(shape)),
        dense: draft(denseFfn(shape)),
        moe: draft(moe(shape)),
        shortcut: draft({ moe_sc_norm: F(e) }),
    };
}

export function mistralLayouts(shape) {
    const { embedding: e, streams, vocab, qkHeads, qkWidth, valueHeads, valueHeadWidth, householder, conv } = shape;
    const qk = qkHeads * qkWidth, v = valueHeads * valueHeadWidth, nh = householder;
    const mixer = (id) => ({
        [`${id}_read`]: F(streams), [`${id}_write`]: F(streams),
        [`${id}_retain`]: F(streams), [`${id}_norm`]: F(e),
    });
    const head = layouts({ token_embd: D(e, vocab), output: D(e, vocab), output_norm: F(e), output_wide_read: F(streams) });
    const layers = shape.blocks.map((block, index) => layouts({
        ...(block !== "-" ? mixer("attn") : {}),
        ...(block.startsWith("M") ? {
            gdp_q: D(e, qk), gdp_k: D(e, nh * qk), gdp_v: D(e, nh * v),
            gdp_decay: D(e, valueHeads), gdp_beta: D(e, nh * valueHeads), gdp_gate: D(e, v), gdp_out: D(v, e),
            gdp_q_conv: F(conv, qk), gdp_k_conv: F(conv, nh * qk), gdp_v_conv: F(conv, nh * v),
            gdp_a_log: F(valueHeads), gdp_dt_bias: F(valueHeads), gdp_o_norm: F(v),
        } : block.startsWith("*") ? {
            ...attention(shape), ...indexer(shape),
        } : {}),
        ...(block === "-" ? { ...mixer("ffn"), ...denseFfn(shape) } :
            block.endsWith("E") ? {
                ...mixer("ffn"), moe_sc_read: F(streams), moe_sc_norm: F(e),
                ...moe(shape),
            } : {}),
    }, `blk.${index}.`));
    return { head, layers };
}

function bindMistralMtp(tensors, groups) {
    const present = (key) => {
        const specs = groups[key];
        const count = specs.filter(({ name }) => tensors.has(name)).length;
        if (count > 0 && count !== specs.length) throw new Error(`Incomplete Mistral MTP ${key} tensors.`);
        return count > 0;
    };
    const flags = Object.fromEntries(["attention", "indexer", "moe", "shortcut", "dense"].map((key) => [key, present(key)]));
    if (flags.moe === flags.dense || (flags.indexer && !flags.attention) || (flags.shortcut && !flags.moe)) {
        throw new Error("Unsupported Mistral MTP tensor layout.");
    }
    return { ...flags, weights: bindWeights(tensors, Object.values(groups).flat(), "Mistral MTP") };
}

export function bindMistral(metadata, tensors, shape, layouts, draftLayouts) {
    const tokens = metadata.get("tokenizer.ggml.tokens");
    const specialCount = metadata.get("tokenizer.ggml.tekken_special_count") ?? 1000;
    if (metadata.get("tokenizer.ggml.pre") !== "tekken" || tokens?.length !== shape.vocab ||
        specialCount < 1 || specialCount + 256 > tokens.length) {
        throw new Error("Invalid Mistral 5 Tekken vocabulary.");
    }
    const layers = layouts.layers.map((specs, i) => bindWeights(tensors, specs, `Mistral block ${i}`));
    const names = new Map([[F32, "F32"], [F16, "F16"], [BF16, "BF16"], [Q8_0, "Q8_0"],
        [IQ2_XXS, "IQ2_XXS"], [MXFP4, "MXFP4"], [Q2_K, "Q2_K"]]);
    const quantization = new Set();
    for (const [i, block] of shape.blocks.entries()) {
        if (block.endsWith("E")) {
            quantization.add(names.get(layers[i].tensor("ffn_up_exps").type));
            quantization.add(names.get(layers[i].tensor("ffn_down_exps").type));
        }
    }
    return { shape, name: shape.name, quantization: [...quantization].join(" + ") || "Dense",
        context: shape.context, specialCount, tokens, layers,
        bos: metadata.get("tokenizer.ggml.bos_token_id"), eos: metadata.get("tokenizer.ggml.eos_token_id"),
        ...(draftLayouts ? { mtp: bindMistralMtp(tensors, draftLayouts) } : {}),
        head: bindWeights(tensors, layouts.head, "Mistral output head") };
}
