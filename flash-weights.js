import { findGgufTensors, readGguf } from "./gguf.js";
import { F16, F32, I8, I32, IQ2_XXS, MXFP4, Q2_K, Q4_K, Q8_0 } from "./flash-kernels.js";
import { flashLayerRatio, flashShape, proShape } from "./flash-layer.js";
import { bindEngram, engramColumns, engramRowBytes, engramWidth } from "./deepseek41-engram.js";
import { deepSeek41Shape, v41Ratio } from "./deepseek41-layer.js";
import { deepSeekVisionExpRevision } from "./deepseek-vision.js";
import { bindWeights, weightLayout as layout } from "./weight-layout.js";
import { bindGlm, detectGlmShape, glmLayouts, glmMetadata } from "./glm-weights.js";
import { bindMistral, detectMistralShape, mistralLayouts, mistralMetadata, mistralMtpLayouts } from "./mistral-weights.js";
import { bindQwen, detectQwenShape, qwenLayouts, qwenMetadata } from "./qwen-weights.js";
import { bindGemma, detectGemmaShape, gemmaLayouts, gemmaMetadata } from "./gemma4-weights.js";

export function flashLayerLayouts(shape = flashShape, index = 3) {
    const { embedding: e, heads, width: d, groups, qRank, outRank, hidden, experts } = shape;
    const outLow = groups * outRank;
    const v41 = shape.variant === "v41";
    const ratio = v41 ? v41Ratio(index, shape) : flashLayerRatio(index, shape);
    const compressor = (width) => ({
        kv: [F16, e, width], gate: [F16, e, width], ape: [F16, width, ratio],
        norm: [F32, ratio === 4 ? width / 2 : width],
    });
    const specs = {
        hc_attn_fn: [F16, 4 * e, 24],
        hc_attn_scale: [F32, 3],
        hc_attn_base: [F32, 24],
        attn_norm: [F32, e],
        attn_q_a: [Q8_0, e, qRank],
        attn_q_a_norm: [F32, qRank],
        attn_q_b: [Q8_0, qRank, heads * d],
        attn_kv: [Q8_0, e, d],
        attn_kv_a_norm: [F32, d],
        attn_sinks: [F32, heads],
        ...Object.fromEntries(!v41 && ratio ? Object.entries(compressor(ratio === 4 ? d * 2 : d))
            .map(([name, spec]) => ["attn_compressor_" + name, spec]) : []),
        ...(ratio === 4 ? {
            "indexer.attn_q_b": [F16, qRank, shape.indexHeads * shape.indexWidth],
            "indexer.proj": [F16, e, shape.indexHeads],
            ...Object.fromEntries(Object.entries(compressor(shape.indexWidth * 2))
                .map(([name, spec]) => ["indexer_compressor_" + name, spec])),
        } : {}),
        ...(v41 && shape.kvSources.includes(index) ? {
            attn_compressor_kv: [F16, e, d],
            ...(ratio === 2 ? { attn_compressor_gate: [F16, e, d] } : {}),
            attn_compressor_norm: [F32, d],
            "indexer.attn_k": [F16, d, shape.indexWidth],
            "indexer.k_norm": [F32, shape.indexWidth],
        } : {}),
        ...(v41 && shape.indexSources.includes(index) ? {
            "indexer.attn_q_b": [F16, qRank, shape.indexHeads * shape.indexWidth],
            "indexer.proj": [F16, e, shape.indexHeads],
        } : {}),
        ...(v41 && shape.engramLayers.includes(index) ? {
            engram_embd: [I8, engramRowBytes, shape.engramRows[shape.engramLayers.indexOf(index)]],
            engram_kv: [F16, engramColumns * engramWidth, 5 * e],
            engram_q_norm: [F32, e, 4],
            engram_k_norm: [F32, e, 4],
        } : {}),
        attn_output_a: [Q8_0, heads / groups * d, outLow],
        attn_output_b: [Q8_0, outLow, e],
        hc_ffn_fn: [F16, 4 * e, 24],
        hc_ffn_scale: [F32, 3],
        hc_ffn_base: [F32, 24],
        ffn_norm: [F32, e],
        ffn_gate_inp: [v41 ? F32 : F16, e, experts],
        ...(!v41 && index < 3 ? { ffn_gate_tid2eid: [I32, shape.selected, shape.vocab] } : {}),
        exp_probs_b: [F32, experts],
        ...(v41 ? { exp_probs_b_vl: [F32, experts] } : {}),
        ffn_gate_exps: [IQ2_XXS, e, hidden, experts],
        ffn_up_exps: [IQ2_XXS, e, hidden, experts],
        ffn_down_exps: [Q2_K, hidden, e, experts],
        ffn_gate_shexp: [Q8_0, e, hidden],
        ffn_up_shexp: [Q8_0, e, hidden],
        ffn_down_shexp: [Q8_0, hidden, e],
    };
    return Object.entries(specs).map(([id, [type, ...dims]]) => {
        const bias = id === "exp_probs_b" || id === "exp_probs_b_vl";
        const alternates = id === "indexer.attn_q_b" && !v41 ? [Q8_0] : id.endsWith("_exps") ? [Q4_K, MXFP4] : [];
        return layout(id, `blk.${index}.${id}.${bias ? "bias" : "weight"}`, type, dims, id === "exp_probs_b_vl" || (bias && !v41),
            alternates);
    });
}

export function flashHeadLayouts(shape) {
    const { embedding: e, vocab } = shape;
    const specs = {
        token_embd: [F16, e, vocab],
        ...(shape.variant !== "v41" ? {
            output_hc_fn: [F16, 4 * e, 4],
            output_hc_scale: [F32, 1],
            output_hc_base: [F32, 4],
        } : {}),
        output_norm: [F32, e],
        output: [Q8_0, e, vocab],
    };
    return Object.entries(specs).map(([id, [type, ...dims]]) => layout(id, `${id}.weight`, type, dims));
}

export async function loadFlashQ2Layer3(file, shape = flashShape) {
    const layouts = flashLayerLayouts(shape);
    return bindWeights(await findGgufTensors(file, layouts), layouts, "block 3");
}

function resolveDeepSeekShape(metadata, testShape) {
    const arch = metadata.get("general.architecture");
    if (arch === "deepseek41") {
        const shape = testShape ?? deepSeek41Shape;
        if (metadata.get("deepseek41.num_hidden_layers") !== shape.layers || shape.variant !== "v41") {
            throw new Error("Unsupported DeepSeek V4.1 Flash layer count.");
        }
        return shape;
    }
    if (arch !== "deepseek4") {
        throw new Error("This browser port accepts DS4 DeepSeek V4, GLM 5.x, Mistral 5, Qwen, and Gemma 4 12B GGUFs.");
    }
    const count = metadata.get("deepseek4.block_count");
    const shape = testShape ?? (count === flashShape.layers ? flashShape : count === proShape.layers ? proShape : null);
    if (!shape || shape.layers !== count) throw new Error(`Unsupported DeepSeek V4 layer count: ${count ?? "missing"}.`);
    const variant = metadata.get("deepseek4.checkpoint_variant");
    if (variant !== undefined) {
        if (variant !== "vision-exp" || shape.variant === "pro" ||
            metadata.get("deepseek4.vision.sidecar_required") !== true ||
            metadata.get("general.source.revision") !== deepSeekVisionExpRevision ||
            metadata.get("deepseek4.attention.layer_norm_rms_epsilon") !== Math.fround(1e-20)) {
            throw new Error("Unsupported DeepSeek V4 Vision Experimental checkpoint metadata.");
        }
        return { ...shape, variant, epsilon: Math.fround(1e-20) };
    }
    return shape;
}

function openV41Q4Parts(files) {
    const stem = "deepseek-v4.1-flash-q4.gguf";
    const name = (file) => file?.name?.toLowerCase();
    const parts = files.filter((file) => name(file) === `${stem}.part1` || name(file) === `${stem}.part2`);
    if (!parts.length) return files;
    const first = parts.find((file) => name(file) === `${stem}.part1`);
    const last = parts.find((file) => name(file) === `${stem}.part2`);
    if (files.length !== 2 || !first || !last) {
        throw new Error("Select both original V4.1 Q4 parts together, or select the joined GGUF by itself.");
    }
    const size = first.size + last.size;
    if (!(first.size > 0) || !(last.size > 0) || !Number.isSafeInteger(size)) {
        throw new Error("Invalid V4.1 Q4 part sizes.");
    }
    return {
        size,
        slice(start, end) {
            if (end <= first.size) return first.slice(start, end);
            if (start >= first.size) return last.slice(start - first.size, end - first.size);
            return new Blob([first.slice(start, first.size), last.slice(0, end - first.size)]);
        },
    };
}

export async function loadModel(files, testShape, { mistralMtp = false } = {}) {
    const source = openV41Q4Parts(Array.isArray(files) ? files : [files]);
    let shape, layers, head, glm, mistral, draftLayouts, qwen, gemma;
    const { metadata, tensors } = await readGguf(source, (metadata) => {
        shape = detectGemmaShape(metadata, testShape);
        if (shape) {
            gemma = gemmaLayouts(shape);
            return [...gemma.head, ...gemma.layers.flat()];
        }
        shape = detectQwenShape(metadata, testShape);
        if (shape) {
            qwen = qwenLayouts(shape);
            return [...qwen.head, ...qwen.layers.flatMap(({ specs }) => specs)];
        }
        shape = detectMistralShape(metadata, testShape);
        if (shape) {
            mistral = mistralLayouts(shape);
            if (mistralMtp) {
                if (shape.nextn !== 1) throw new Error("This Mistral GGUF does not declare a supported built-in MTP block.");
                draftLayouts = mistralMtpLayouts(shape);
            }
            return [...mistral.head, ...mistral.layers.flat(), ...Object.values(draftLayouts ?? {}).flat()];
        }
        shape = detectGlmShape(metadata, testShape);
        if (shape) {
            glm = glmLayouts(shape);
            return [...glm.head, ...glm.layers.flat()];
        }
        shape = resolveDeepSeekShape(metadata, testShape);
        layers = Array.from({ length: shape.layers }, (_, i) => flashLayerLayouts(shape, i));
        head = flashHeadLayouts(shape);
        return [...head, ...layers.flat()];
    }, {
        ...gemmaMetadata,
        ...glmMetadata,
        ...mistralMetadata,
        ...qwenMetadata,
        "general.architecture": "text",
        "general.source.revision": "text",
        "deepseek4.block_count": "integer",
        "deepseek4.context_length": "integer",
        "deepseek4.checkpoint_variant": "text",
        "deepseek4.vision.sidecar_required": "boolean",
        "deepseek4.attention.layer_norm_rms_epsilon": "float",
        "deepseek4.attention.compress_ratios": { items: "integer", limit: 128 },
        "deepseek41.num_hidden_layers": "integer",
        "deepseek41.max_position_embeddings": "integer",
        "deepseek41.compress_ratios": { items: "integer", limit: 40 },
        "deepseek41.kv_source_layer_ids": { items: "integer", limit: 4 },
        "deepseek41.index_source_layer_ids": { items: "integer", limit: 8 },
        "deepseek41.candidate_source_layer_id": "integer",
        "deepseek41.candidate_topk_blocks": "integer",
        "deepseek41.candidate_block_size": "integer",
        "deepseek41.engram.encoding": "text",
        "deepseek41.engram.layer_ids": { items: "integer", limit: 2 },
        "deepseek41.engram.rows": { items: "integer", limit: 2 },
        "deepseek41.engram.pad_id": "integer",
        "deepseek41.engram.compressed_vocab_size": "integer",
        "deepseek41.engram.primes": { items: "integer", limit: 2 * engramColumns },
        "deepseek41.engram.multipliers": { items: "uint64", limit: 8 },
        "deepseek41.engram.token_map": { items: "integer", limit: testShape?.vocab ?? flashShape.vocab },
        "tokenizer.ggml.pre": "text",
        "tokenizer.ggml.tokens": { items: "text", limit: testShape?.vocab ?? 262144 },
        "tokenizer.ggml.merges": { items: "text", limit: 1_000_000 },
    });
    if (gemma) return bindGemma(metadata, tensors, shape, gemma);
    if (qwen) return bindQwen(metadata, tensors, shape, qwen);
    if (mistral) return bindMistral(metadata, tensors, shape, mistral, draftLayouts);
    if (glm) return bindGlm(metadata, tensors, shape, glm);
    const v41 = shape.variant === "v41";
    const context = metadata.get(v41 ? "deepseek41.max_position_embeddings" : "deepseek4.context_length");
    const ratios = metadata.get(v41 ? "deepseek41.compress_ratios" : "deepseek4.attention.compress_ratios");
    const ratio = v41 ? v41Ratio : flashLayerRatio;
    if (!context || (v41 && context !== shape.maxContext) || !ratios || layers.some((_, i) => ratio(i, shape) !== ratios[i])) {
        throw new Error("Invalid context length or compression schedule for the DeepSeek checkpoint.");
    }
    if (v41) {
        for (const [key, expected] of [
            ["kv_source_layer_ids", shape.kvSources], ["index_source_layer_ids", shape.indexSources],
            ["engram.layer_ids", shape.engramLayers], ["engram.rows", shape.engramRows],
            ["candidate_source_layer_id", shape.ratioOneStart], ["candidate_topk_blocks", shape.candidateBlocks],
            ["candidate_block_size", 8],
        ]) {
            const actual = metadata.get(`deepseek41.${key}`);
            if (Array.isArray(expected)
                ? actual?.length !== expected.length || expected.some((v, i) => actual[i] !== v)
                : actual !== expected) {
                throw new Error(`Unsupported V4.1 metadata: ${key}.`);
            }
        }
    }
    const tokens = metadata.get("tokenizer.ggml.tokens");
    const merges = metadata.get("tokenizer.ggml.merges");
    if (metadata.get("tokenizer.ggml.pre") !== "joyai-llm" || tokens?.length !== shape.vocab || !merges) {
        throw new Error("The DeepSeek V4 GGUF is missing its JoyAI tokenizer tables.");
    }
    const modelLayers = layers.map((specs, i) => bindWeights(tensors, specs, `block ${i}`));
    const quants = new Set();
    for (const [i, layer] of modelLayers.entries()) {
        const gate = layer.tensor("ffn_gate_exps").type;
        const up = layer.tensor("ffn_up_exps").type;
        const down = layer.tensor("ffn_down_exps").type;
        let quant;
        if (gate === up && gate === IQ2_XXS && down === Q2_K) quant = "Q2";
        if (gate === up && gate === down && gate === Q4_K) quant = "Q4_K";
        if (gate === up && gate === down && gate === MXFP4) quant = "MXFP4";
        if (!quant) throw new Error(`Block ${i} has an unsupported routed quantization mix (${gate}/${up}/${down}).`);
        quants.add(quant);
    }
    const name = v41 ? "DeepSeek V4.1 Flash" : shape.variant === "pro" ? "DeepSeek V4 Pro" :
        shape.variant === "vision-exp" ? "DeepSeek V4 Flash Vision Experimental" : "DeepSeek V4 Flash";
    const visualRouting = v41 && layers.every((_, i) => tensors.has(`blk.${i}.exp_probs_b_vl.bias`));
    return { shape, context, tokens, merges, name, quantization: [...quants].join(" + "), visualRouting,
        sourceRevision: metadata.get("general.source.revision"),
        ...(v41 ? { engram: bindEngram(metadata, shape) } : {}),
        head: bindWeights(tensors, head, "output head"), layers: modelLayers };
}

export async function loadDeepSeek(files, testShape) {
    const model = await loadModel(files, testShape);
    if (model.shape.family) throw new Error("Expected DeepSeek weights.");
    return model;
}

export async function loadDeepSeekV4(files, testShape) {
    const model = await loadDeepSeek(files, testShape);
    if (model.shape.variant === "v41" || model.shape.family) throw new Error("Expected a DeepSeek V4 checkpoint.");
    return model;
}

export async function loadFlashQ2(file, shape = flashShape) {
    const model = await loadDeepSeekV4(file, shape);
    if (model.quantization !== "Q2") throw new Error("Expected the DS4 Flash Q2 checkpoint.");
    return model;
}
