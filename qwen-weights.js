import { BF16, F16, F32, flashRowBytes, IQ2_XXS, MXFP4, Q2_K, Q4_0, Q4_K, Q8_0 } from "./flash-kernels.js";
import { bindWeights, weightLayout } from "./weight-layout.js";

export const qwenNgramTensor = "per_layer_token_embd.weight";

const qwen38 = {
    family: "qwen", variant: "qwen38", name: "Qwen3.8 Flash Next", layers: 48, embedding: 2560, vocab: 248320,
    heads: 24, kvHeads: 2, width: 256, rotary: 64, expertCount: 512, selected: 10, hidden: 640,
    streams: 4, rank: 320, linearKeyHeads: 16, linearValueHeads: 48, linearWidth: 128, linearConv: 4,
    indexHeads: 4, indexWidth: 128, indexTopK: 2048, interval: 4,
    pleLayer: 1, ngram: 3, ngramHeads: 8, pleConv: 4, ngramWidth: 160, pleEos: 248044,
};
const qwen35 = {
    ...qwen38, variant: "qwen35", name: "Qwen4-35B-A3B", layers: 40, embedding: 2048, heads: 16,
    expertCount: 256, selected: 8, hidden: 512, rank: 256, linearValueHeads: 32, ngramWidth: 128,
};
const keys = {
    embedding: "embedding_length", heads: "attention.head_count", kvHeads: "attention.head_count_kv",
    width: "attention.key_length", rotary: "rope.dimension_count", expertCount: "expert_count",
    selected: "expert_used_count", hidden: "expert_feed_forward_length", streams: "hyper_connection.count",
    rank: "hyper_connection.low_rank", linearKeyHeads: "ssm.group_count", linearValueHeads: "ssm.time_step_rank",
    linearWidth: "ssm.state_size", linearConv: "ssm.conv_kernel", indexHeads: "attention.indexer.head_count",
    indexWidth: "attention.indexer.key_length", indexTopK: "attention.indexer.top_k", interval: "full_attention_interval",
    ngram: "ple.ngram_size", ngramHeads: "ple.heads_per_ngram", pleConv: "ple.conv_kernel",
    ngramWidth: "embedding_length_per_layer_input", pleEos: "ple.eos_token_id",
};
const otherKeys = ["block_count", "nextn_predict_layers", "context_length", "attention.value_length",
    "expert_shared_feed_forward_length", "ssm.inner_size"];
const list = { items: "wide-integer", limit: 128 };

export const qwenMetadata = {
    ...Object.fromEntries([...Object.values(keys), ...otherKeys].map((key) => [`qwen4exp.${key}`, "integer"])),
    "qwen4exp.rope.freq_base": "float",
    "qwen4exp.attention.layer_norm_rms_epsilon": "float",
    "qwen4exp.attention.compress_ratios": list,
    "qwen4exp.ple.layers": list,
    "qwen4exp.ple.layer_multipliers": list,
    "qwen4exp.ple.head_offsets": list,
    "qwen4exp.ple.head_vocab_sizes": list,
};

export function qwenLinear(shape, index) {
    return (index + 1) % shape.interval !== 0;
}

export function detectQwenShape(metadata, testShape) {
    if (metadata.get("general.architecture") !== "qwen4exp") return null;
    const get = (key) => metadata.get(`qwen4exp.${key}`);
    const embedding = get("embedding_length");
    const shape = testShape ?? (embedding === qwen38.embedding ? qwen38 : embedding === qwen35.embedding ? qwen35 : null);
    const draft = get("nextn_predict_layers") ?? 0;
    if (!shape || shape.family !== "qwen" || (draft !== 0 && draft !== 1) ||
        get("block_count") !== shape.layers + draft ||
        Object.entries(keys).some(([prop, key]) => get(key) !== shape[prop]) ||
        get("attention.value_length") !== shape.width || get("expert_shared_feed_forward_length") !== shape.hidden ||
        get("ssm.inner_size") !== shape.linearValueHeads * shape.linearWidth) {
        throw new Error("Unsupported Qwen trunk or tensor dimensions.");
    }
    const ratios = get("attention.compress_ratios");
    const pleLayers = get("ple.layers");
    const multipliers = get("ple.layer_multipliers");
    const offsets = get("ple.head_offsets");
    const widths = get("ple.head_vocab_sizes");
    const heads = (shape.ngram - 1) * shape.ngramHeads;
    if (!ratios || ratios.length < shape.layers + draft ||
        ratios.slice(0, shape.layers + draft).some((r, i) => r !== (i < shape.layers && qwenLinear(shape, i) ? 0n : 4n)) ||
        pleLayers?.length !== 1 || pleLayers[0] !== BigInt(shape.pleLayer) || multipliers?.length !== shape.ngram ||
        offsets?.length !== heads || widths?.length !== heads || offsets.some((x) => x > 0xffffffffn) ||
        widths.some((x) => x === 0n || x > 0xffffffffn)) {
        throw new Error("Unsupported Qwen attention schedule or n-gram hash metadata.");
    }
    const context = get("context_length"), epsilon = get("attention.layer_norm_rms_epsilon"), ropeBase = get("rope.freq_base");
    if (!(context > 0) || !(epsilon > 0) || !(ropeBase > 0)) throw new Error("Invalid Qwen context, epsilon, or RoPE base.");
    const ngramRows = Math.max(...offsets.map((offset, i) => Number(offset + widths[i])));
    if (ngramRows > 0xffffffff || shape.pleEos >= shape.vocab || shape.ngramWidth * heads !== shape.embedding) {
        throw new Error("Invalid Qwen n-gram table range.");
    }
    return { ...shape, context, epsilon, ropeBase, ngramRows, hash: { multipliers, offsets, widths } };
}

const plain = [F32, F16, Q8_0, Q4_0];
const quant = [Q2_K, Q4_K, IQ2_XXS, MXFP4];

function matrix(id, name, dims, optional, extra = []) {
    const types = [...plain, ...extra].filter((t) => t === F32 || t === F16 ||
        (t === IQ2_XXS || t === Q2_K || t === Q4_K ? dims[0] % 256 === 0 : dims[0] % 32 === 0));
    return weightLayout(id, name, BF16, dims, optional, types);
}

export function qwenLayouts(shape) {
    const { embedding: e, streams, rank, vocab, heads, kvHeads, width, linearWidth: d, linearKeyHeads,
        linearValueHeads, linearConv, pleLayer, pleConv, indexHeads, indexWidth, expertCount, hidden } = shape;
    const wide = e * streams;
    const kv = kvHeads * width;
    const qkv = (2 * linearKeyHeads + linearValueHeads) * d;
    const lv = linearValueHeads * d;
    const vec = (id, prefix, n, suffix = ".weight") => weightLayout(id, `${prefix}${id}${suffix}`, F32, [n]);
    const ngrams = {
        ...weightLayout("ngrams", qwenNgramTensor, BF16, [shape.ngramWidth, shape.ngramRows]),
        minimumLastDim: true,
    };
    const head = [
        matrix("token_embd", "token_embd.weight", [e, vocab]), matrix("output", "output.weight", [e, vocab]),
        vec("output_hc_norm", "", wide), matrix("output_hc_down", "output_hc_down.weight", [wide, rank]),
        matrix("output_hc_up", "output_hc_up.weight", [rank, wide]), ngrams,
    ];
    const layers = Array.from({ length: shape.layers }, (_, i) => {
        const prefix = `blk.${i}.`;
        const specs = [], pairs = [];
        const add = (id, dims, optional, extra) => {
            const def = matrix(id, `${prefix}${id}.weight`, dims, optional, extra);
            specs.push(def);
            return def;
        };
        const vector = (id, n, suffix) => specs.push(vec(id, prefix, n, suffix));
        const pair = (packed, a, b, inputs, rowsA, rowsB) => {
            const whole = add(packed, [inputs, rowsA + rowsB], true);
            const first = add(a, [inputs, rowsA], true);
            const last = add(b, [inputs, rowsB], true);
            pairs.push({ whole, first, last, rowsA, rowsB });
        };
        for (const kind of ["attn", "ffn"]) {
            const stem = `hc_${kind}`;
            vector(`${stem}_norm`, wide);
            pair(`${stem}_down_inject`, `${stem}_down`, `${stem}_inject`, wide, rank, streams);
            add(`${stem}_up`, [rank, wide]);
        }
        if (qwenLinear(shape, i)) {
            pair("attn_qkv_gate", "attn_qkv", "attn_gate", e, qkv, lv);
            specs.push(weightLayout("ssm_conv1d", `${prefix}ssm_conv1d.weight`, F32, [linearConv, qkv]));
            vector("ssm_dt", linearValueHeads, ".bias");
            vector("ssm_a", linearValueHeads, "");
            pair("ssm_beta_alpha", "ssm_beta", "ssm_alpha", e, linearValueHeads, linearValueHeads);
            vector("ssm_norm", d);
            add("ssm_out", [lv, e]);
        } else {
            add("attn_q", [e, 2 * heads * width]);
            add("attn_k", [e, kv]);
            add("attn_v", [e, kv]);
            add("attn_output", [heads * width, e]);
            vector("attn_q_norm", width);
            vector("attn_k_norm", width);
            add("indexer.q_proj", [e, indexHeads * indexWidth]);
            add("indexer.k_proj", [e, indexWidth]);
            vector("indexer.q_norm", indexWidth);
            vector("indexer.k_norm", indexWidth);
        }
        if (i === pleLayer) {
            add("ple_key", [e, wide]);
            add("ple_value", [e, e]);
            for (const kind of ["key", "query", "conv"]) vector(`ple_norm_${kind}`, wide);
            add("ple_conv1d", [pleConv, wide]);
        }
        specs.push(weightLayout("ffn_gate_inp", `${prefix}ffn_gate_inp.weight`, F32, [e, expertCount]));
        const shared = weightLayout("ffn_gate_inp_shexp", `${prefix}ffn_gate_inp_shexp.weight`, F32, [e]);
        specs.push({ ...shared, shapeAlternatives: [[e, 1]] });
        for (const kind of ["gate", "up"]) {
            add(`ffn_${kind}_exps`, [e, hidden, expertCount], false, quant);
            add(`ffn_${kind}_shexp`, [e, hidden]);
        }
        const down = add("ffn_down_exps", [hidden, e, expertCount], false, quant);
        if (hidden % 256) {
            const padded = Math.ceil(hidden / 256) * 256;
            down.dimensionsByType = new Map([[Q2_K, [padded, e, expertCount]]]);
            down.otherStrides.set(Q2_K, flashRowBytes(Q2_K, padded));
        }
        add("ffn_down_shexp", [hidden, e]);
        return { specs, pairs };
    });
    return { head, layers };
}

function tensorRows(t, start, rows) {
    return {
        ...t, rows,
        readRows(offset, count) {
            if (!Number.isSafeInteger(offset) || !Number.isSafeInteger(count) ||
                offset < 0 || count <= 0 || count > rows - offset) throw new RangeError("Invalid packed Qwen row range.");
            return t.readRows(start + offset, count);
        },
    };
}

export function bindQwen(metadata, tensors, shape, layouts) {
    const tokens = metadata.get("tokenizer.ggml.tokens");
    const pre = metadata.get("tokenizer.ggml.pre"), merges = metadata.get("tokenizer.ggml.merges");
    if ((pre !== "qwen4" && pre !== "qwen35") || tokens?.length !== shape.vocab || (pre === "qwen35" && !merges)) {
        throw new Error("Unsupported or missing Qwen tokenizer vocabulary.");
    }
    const quants = new Set();
    const names = new Map([[F32, "F32"], [F16, "F16"], [BF16, "BF16"], [Q4_0, "Q4_0"], [Q8_0, "Q8_0"],
        [Q2_K, "Q2_K"], [IQ2_XXS, "IQ2_XXS"], [MXFP4, "MXFP4"], [Q4_K, "Q4_K"]]);
    const layers = layouts.layers.map(({ specs, pairs }, i) => {
        const all = new Map();
        for (const spec of specs) {
            const t = tensors.get(spec.name);
            if (t) all.set(spec.name, t);
        }
        for (const { whole, first, last, rowsA, rowsB } of pairs) {
            const packed = all.get(whole.name);
            if (packed) {
                all.set(first.name, tensorRows(packed, 0, rowsA));
                all.set(last.name, tensorRows(packed, rowsA, rowsB));
            } else if (!all.has(first.name) || !all.has(last.name)) {
                throw new Error(`Missing ${whole.name} or its paired split tensors.`);
            }
        }
        const weights = bindWeights(all, specs, `Qwen block ${i}`);
        const gate = weights.tensor("ffn_gate_exps").type;
        if (gate !== weights.tensor("ffn_up_exps").type) throw new Error(`Qwen block ${i} has mismatched gate/up quantization.`);
        quants.add(names.get(gate));
        quants.add(names.get(weights.tensor("ffn_down_exps").type));
        return weights;
    });
    return { shape, name: shape.name, quantization: [...quants].join(" + "), context: shape.context, tokens, layers, pre, merges,
        head: bindWeights(tensors, layouts.head, "Qwen output head") };
}
