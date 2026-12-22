import { engramColumns, engramWidth } from "./deepseek41-engram.js";
import { deepSeek41Shape, v41Ratio } from "./deepseek41-layer.js";
import { deepSeekVisionExpRevision, deepSeekVisionLayouts, v41ImageMarker } from "./deepseek-vision.js";
import { BF16, F16, F32, flashRowBytes, I8, I32, IQ2_XXS, MXFP4, Q2_K, Q4_K, Q8_0 } from "./flash-kernels.js";
import { createFlashLayerState, flashLayerRatio, windowRows } from "./flash-layer.js";
import { byteSymbols, flashSpecials, v41System } from "./flash-tokenizer.js";
import { flashHeadLayouts, flashLayerLayouts } from "./flash-weights.js";
import { glmSpecials } from "./glm-tokenizer.js";
import { glmVisionLayouts } from "./glm-vision.js";
import { glmFlashShape, glmFullShape, glmLayouts, isKda } from "./glm-weights.js";
import { mistralBlocks, mistralLayouts, mistralMtpLayouts } from "./mistral-weights.js";
import { mistralVisionLayouts } from "./mistral-vision.js";
import { qwenVisionLayouts } from "./qwen-vision.js";
import { qwenLayouts, qwenLinear } from "./qwen-weights.js";
import { encodeHalf } from "./numeric.js";

export const fixtureShape = Object.freeze({
    embedding: 512, heads: 2, width: 128, groups: 2, qRank: 32, outRank: 32,
    hidden: 512, experts: 8, selected: 6,
});

export function packedWeights({ id, type, dims, stride }, random) {
    const data = new Uint8Array(stride * dims.slice(1).reduce((product, n) => product * n, 1));
    const view = new DataView(data.buffer);
    const signed = (n) => random() % (2 * n + 1) - n;
    if (type === F32) {
        for (let offset = 0; offset < data.length; offset += 4) {
            let v = signed(17) / 64;
            if (id.endsWith("_norm")) v += 1;
            if (id.endsWith("_scale")) v += 0.5;
            if (id === "exp_probs_b") v += offset / 16;
            view.setFloat32(offset, v, true);
        }
    } else if (type === F16 || type === BF16) {
        const bits = type === BF16 ? new DataView(new ArrayBuffer(4)) : null;
        for (let offset = 0; offset < data.length; offset += 2) {
            const v = signed(42) / (id.endsWith("_ape") ? 64 : 1024);
            if (bits) {
                bits.setFloat32(0, v, true);
                view.setUint16(offset, bits.getUint16(2, true), true);
            } else {
                view.setUint16(offset, encodeHalf(v), true);
            }
        }
    } else {
        const blockBytes = flashRowBytes(type, type === Q2_K || type === Q4_K || type === IQ2_XXS ? 256 : 32);
        for (let offset = 0; offset < data.length; offset += blockBytes) {
            for (let i = 0; i < blockBytes; i++) {
                data[offset + i] = blockBytes === 34 ? signed(31) & 255 : random() & 255;
            }
            if (type === MXFP4) {
                view.setUint8(offset, 117 + random() % 5);
                continue;
            }
            const scaleOffset = offset + (type === Q2_K ? 80 : 0);
            view.setUint16(scaleOffset, encodeHalf((1 + random() % 5) / 4096), true);
            if (type === Q2_K) view.setUint16(offset + 82, encodeHalf((1 + random() % 5) / 8192), true);
            if (type === Q4_K) view.setUint16(offset + 2, encodeHalf((1 + random() % 5) / 8192), true);
        }
    }
    return data;
}

export function fixtureGguf(layouts, tensors, metadata = []) {
    const names = layouts.map(({ name }) => new TextEncoder().encode(name));
    const header = 24 + metadata.reduce((total, record) => total + record.byteLength, 0);
    const directoryBytes = layouts.reduce((n, { dims }, i) => n + 24 + 8 * dims.length + names[i].length, header);
    const directory = new Uint8Array(Math.ceil(directoryBytes / 32) * 32);
    const view = new DataView(directory.buffer);
    view.setUint32(0, 0x46554747, true);
    view.setUint32(4, 3, true);
    view.setBigUint64(8, BigInt(layouts.length), true);
    view.setBigUint64(16, BigInt(metadata.length), true);
    let cursor = 24;
    for (const record of metadata) {
        directory.set(record, cursor);
        cursor += record.byteLength;
    }
    let offset = 0;
    const payload = [];
    for (const [i, { type, dims }] of layouts.entries()) {
        const name = names[i];
        view.setBigUint64(cursor, BigInt(name.length), true);
        directory.set(name, cursor + 8);
        cursor += 8 + name.length;
        view.setUint32(cursor, dims.length, true);
        cursor += 4;
        for (const dim of dims) {
            view.setBigUint64(cursor, BigInt(dim), true);
            cursor += 8;
        }
        view.setUint32(cursor, type, true);
        view.setBigUint64(cursor + 4, BigInt(offset), true);
        cursor += 12;
        const data = tensors[i];
        const padding = (32 - data.length % 32) % 32;
        payload.push(data, new Uint8Array(padding));
        offset += data.length + padding;
    }
    return new Blob([directory, ...payload]);
}

export function fixtureRandom() {
    let seed = 0xa2485691;
    return () => {
        seed ^= seed << 13;
        seed ^= seed >>> 17;
        seed ^= seed << 5;
        return seed >>> 0;
    };
}

export function makeFlashFixture() {
    const random = fixtureRandom();
    const shape = fixtureShape;
    const layouts = flashLayerLayouts(shape);
    const tensors = layouts.map((spec) => packedWeights(spec, random));
    const state = createFlashLayerState();
    const signal = (width, amplitude) => Float32Array.from({ length: width }, () =>
        ((random() % 513) - 256) * amplitude / 256);
    state.position = windowRows - 1;
    for (let i = 0; i < state.position; i++) {
        state.raw.push(signal(shape.width, 0.5));
        state.pendingKV.push(signal(shape.width, 0.75));
        state.pendingScores.push(signal(shape.width, 1.25));
    }
    const inputs = [signal(4 * shape.embedding, 0.5), signal(4 * shape.embedding, 0.5)];
    return { shape, layouts, tensors, file: fixtureGguf(layouts, tensors), state, inputs };
}

function concat(parts) {
    const result = new Uint8Array(parts.reduce((bytes, part) => bytes + part.byteLength, 0));
    let cursor = 0;
    for (const part of parts) {
        result.set(part, cursor);
        cursor += part.byteLength;
    }
    return result;
}

function u64(n) {
    const bytes = new Uint8Array(8);
    new DataView(bytes.buffer).setBigUint64(0, BigInt(n), true);
    return bytes;
}

function u32(n) {
    const bytes = new Uint8Array(4);
    new DataView(bytes.buffer).setUint32(0, n, true);
    return bytes;
}

function text(s) {
    const bytes = new TextEncoder().encode(s);
    return concat([u64(bytes.length), bytes]);
}

export function makeGenerationFixture(layers = 4, { variant = "flash", quantization = "Q2", splitAt = 0,
    sourceRevision = variant === "vision-exp" ? deepSeekVisionExpRevision : undefined } = {}) {
    const v41 = variant === "v41";
    const tokens = [...byteSymbols, ...Object.values(flashSpecials), ...(v41 ? [v41System] : []),
        ...(v41 && sourceRevision ? [v41ImageMarker] : [])];
    const bang = tokens.indexOf("!");
    const eos = tokens.indexOf(flashSpecials.eos);
    const shape = {
        embedding: 256, heads: 1, width: 128, groups: 1, qRank: 32, outRank: 32,
        hidden: 256, experts: 3, selected: 2, indexHeads: 1, indexWidth: 128, indexTopK: 1,
        vocab: tokens.length, layers, variant, expertScale: variant === "pro" ? 2.5 : 1.5,
    };
    if (v41) {
        if (layers < 6) throw new Error("The V4.1 fixture needs at least six layers.");
        const full = layers === deepSeek41Shape.layers;
        Object.assign(shape, {
            maxContext: 128, ratioOneStart: full ? 20 : 4, candidateBlocks: 1,
            kvSources: full ? deepSeek41Shape.kvSources : [2, 4],
            indexSources: full ? deepSeek41Shape.indexSources : [2, 4, 5],
            engramLayers: full ? deepSeek41Shape.engramLayers : [1, 4],
            engramRows: [7 * engramColumns, 11 * engramColumns],
        });
    }
    const blockLayouts = (index) => flashLayerLayouts(shape, index).map((spec) => {
        const isQ4 = quantization === "Q4_K" || (quantization === "mixed" && index === layers - 1);
        if (!spec.id.endsWith("_exps") || (!isQ4 && quantization !== "MXFP4")) return spec;
        const type = isQ4 ? Q4_K : MXFP4;
        return { ...spec, type, stride: flashRowBytes(type, spec.dims[0]) };
    }).filter(({ id }) => id !== "exp_probs_b_vl" || sourceRevision);
    const layouts = [...flashHeadLayouts(shape),
        ...Array.from({ length: layers }, (_, i) => blockLayouts(i)).flat()];
    const random = fixtureRandom();
    const tensors = layouts.map((spec) => {
        const { type, id, stride, dims } = spec;
        if (type === I8) {
            const data = new Uint8Array(stride * dims[1]);
            for (let row = 0; row < dims[1]; row++) {
                const offset = row * stride;
                for (let col = 0; col < engramWidth; col++) {
                    data[offset + col] = (random() % 2 ? 0x38 : 0xb8) + (random() % 8);
                }
                data.fill(124, offset + engramWidth, offset + stride);
            }
            return data;
        }
        if (type === I32) {
            const data = new Uint8Array(stride * dims[1]);
            const view = new DataView(data.buffer);
            for (let id = 0; id < dims[1]; id++) {
                view.setInt32(id * stride, id % shape.experts, true);
                view.setInt32(id * stride + 4, (id + 1) % shape.experts, true);
            }
            return data;
        }
        const data = packedWeights(spec, random);
        const view = new DataView(data.buffer);
        // Leave residual coordinate zero unchanged by the layer outputs. The
        // output head uses its sign to emit "!" and then EOS on the next step.
        if (id === "token_embd") {
            for (let token = 0; token < dims[1]; token++) {
                view.setUint16(token * stride, encodeHalf(token === bang ? -1 : 1), true);
            }
        } else if (id === "output_norm") {
            // Keep unrelated coordinates from rounding the signal to zero in the Q8 activation block.
            data.fill(0);
            view.setFloat32(0, 1, true);
        } else if (id === "output") {
            data.fill(0);
            view.setUint16(bang * stride, encodeHalf(1), true);
            view.setUint16(eos * stride, encodeHalf(1), true);
            view.setInt8(bang * stride + 2, 1);
            view.setInt8(eos * stride + 2, -1);
        } else if (id === "attn_output_b" || id === "ffn_down_shexp") {
            data.fill(0, 0, stride);
        } else if (id === "engram_kv") {
            data.fill(0, 4 * shape.embedding * stride, (4 * shape.embedding + 1) * stride);
        } else if (id === "ffn_down_exps") {
            for (let expert = 0; expert < shape.experts; expert++) {
                const row = expert * shape.embedding * stride;
                data.fill(0, row, row + stride);
            }
        }
        return data;
    });
    const kv = (key, type, ...value) => concat([text(key), u32(type), ...value]);
    const u32Array = (key, values) => kv(key, 9, u32(4), u64(values.length), ...values.map(u32));
    const metadata = [
        kv("general.architecture", 8, text(v41 ? "deepseek41" : "deepseek4")),
        kv("tokenizer.ggml.pre", 8, text("joyai-llm")),
        kv("tokenizer.ggml.tokens", 9, u32(8), u64(tokens.length), ...tokens.map(text)),
        kv("tokenizer.ggml.merges", 9, u32(8), u64(0)),
    ];
    if (sourceRevision) metadata.push(kv("general.source.revision", 8, text(sourceRevision)));
    if (variant === "vision-exp") {
        const epsilon = new Uint8Array(4);
        new DataView(epsilon.buffer).setFloat32(0, 1e-20, true);
        metadata.push(kv("deepseek4.checkpoint_variant", 8, text(variant)),
            kv("deepseek4.vision.sidecar_required", 7, Uint8Array.of(1)),
            kv("deepseek4.attention.layer_norm_rms_epsilon", 6, epsilon));
    }
    if (v41) {
        metadata.push(
            kv("deepseek41.num_hidden_layers", 4, u32(layers)),
            kv("deepseek41.max_position_embeddings", 4, u32(shape.maxContext)),
            u32Array("deepseek41.compress_ratios", Array.from({ length: layers }, (_, i) => v41Ratio(i, shape))),
            u32Array("deepseek41.kv_source_layer_ids", shape.kvSources),
            u32Array("deepseek41.index_source_layer_ids", shape.indexSources),
            kv("deepseek41.candidate_source_layer_id", 4, u32(shape.ratioOneStart)),
            kv("deepseek41.candidate_topk_blocks", 4, u32(shape.candidateBlocks)),
            kv("deepseek41.candidate_block_size", 4, u32(8)),
            kv("deepseek41.engram.encoding", 8, text("e4m3_e8m0_32_row264")),
            u32Array("deepseek41.engram.layer_ids", shape.engramLayers),
            u32Array("deepseek41.engram.rows", shape.engramRows),
            kv("deepseek41.engram.pad_id", 4, u32(0)),
            kv("deepseek41.engram.compressed_vocab_size", 4, u32(tokens.length)),
            u32Array("deepseek41.engram.token_map", Array.from(tokens.keys())),
            u32Array("deepseek41.engram.primes", [...Array(engramColumns).fill(7), ...Array(engramColumns).fill(11)]),
            kv("deepseek41.engram.multipliers", 9, u32(10), u64(8),
                ...Array.from({ length: 8 }, (_, i) => u64(0x20000000000005n + BigInt(i * 2)))),
        );
    } else {
        metadata.push(
            kv("deepseek4.block_count", 4, u32(layers)),
            kv("deepseek4.context_length", 10, u64(128)),
            u32Array("deepseek4.attention.compress_ratios", Array.from({ length: layers }, (_, i) => flashLayerRatio(i, shape))),
        );
    }
    const files = [];
    if (splitAt === 0) {
        files.push(fixtureGguf(layouts, tensors, metadata));
    } else {
        const first = [];
        const last = [];
        for (const [i, spec] of layouts.entries()) {
            const block = /^blk\.(\d+)\./.exec(spec.name);
            const part = spec.id === "token_embd" || (block && Number(block[1]) < splitAt) ? first : last;
            part.push(i);
        }
        const pack = (indices, metadata) => fixtureGguf(
            indices.map((i) => layouts[i]), indices.map((i) => tensors[i]), metadata);
        files.push(pack(first, metadata), pack(last));
    }
    return { file: files[0], files, shape, bang };
}

export function makeDeepSeekVisionFixture(v41, depth = v41 ? 6 : 4) {
    const sourceRevision = v41 ? "synthetic-v41-vision" : deepSeekVisionExpRevision;
    const llm = makeGenerationFixture(depth, { variant: v41 ? "v41" : "vision-exp", sourceRevision });
    const visionShape = { dim: 32, hidden: 48, count: 32, heads: 2, minPixels: 1, imageToken: llm.shape.vocab - 1 };
    const { dim, hidden, count, heads, minPixels, imageToken } = visionShape;
    const { embedding, layers: languageLayers, experts } = llm.shape;
    const { stem, layers, biases } = deepSeekVisionLayouts({ ...visionShape, embedding, languageLayers, experts }, v41);
    const specs = [...stem, ...layers.flat(), ...biases], random = fixtureRandom();
    const weights = specs.map((spec) => {
        const data = packedWeights(spec, random);
        const view = new DataView(data.buffer);
        if (["norm1", "norm2", "post_norm"].includes(spec.id)) {
            for (let i = 0; i < data.length / 2; i++) view.setUint16(i * 2, 0x3f80 + (i * 13 % 31) - 16, true);
        }
        if (spec.id.startsWith("router")) {
            data.fill(0);
            view.setFloat32((experts - 1) * 4, 100, true);
        }
        return data;
    });
    const props = {
        embedding_length: dim, feed_forward_length: hidden, block_count: count, "attention.head_count": heads,
        projection_length: embedding, "language.block_count": languageLayers, "language.expert_count": experts,
        patch_size: 14, downsample_ratio: 3, "image.min_pixels": minPixels, "image.max_tokens": v41 ? 1024 : 384,
        "image.max_width_height_ratio": v41 ? 0 : 8, ...(v41 ? { "image.token_id": imageToken } : {}),
    };
    const epsilon = new Uint8Array(4);
    new DataView(epsilon.buffer).setFloat32(0, 1e-6, true);
    const visionFile = fixtureGguf(specs, weights, [
        concat([text("general.architecture"), u32(8), text("deepseek4-vision")]),
        concat([text("general.source.revision"), u32(8), text(sourceRevision)]),
        concat([text("deepseek4-vision.checkpoint_variant"), u32(8), text(v41 ? "v4.1-flash" : "vision-exp")]),
        concat([text("deepseek4-vision.attention.layer_norm_rms_epsilon"), u32(6), epsilon]),
        ...Object.entries(props).map(([key, value]) => concat([text(`deepseek4-vision.${key}`), u32(4), u32(value)])),
    ]);
    const width = 65, height = 87;
    const rgba = Uint8ClampedArray.from({ length: width * height * 4 }, (_, i) => i % 4 === 3 ? 255 : i * 37 % 256);
    // Independent scalar output from the 32-block BF16 encoder.
    const indices = [0, 43, 255, 299, 562, 800, 1013, 1110, 1299, 1488, 1535];
    const values = v41 ? [-0.030517578125, 0.1923828125, 0.130859375, 0.023681640625, 0.130859375, 0.08154296875,
        0.04296875, 0.00543212890625, 0.0004863739013671875, 0.054931640625, 0.028076171875] :
        [0.042724609375, 0.197265625, 0.1083984375, 0.054931640625, 0.125, -0.006103515625,
            0.023681640625, 0.017333984375, -0.072265625, 0.01324462890625, -0.000545501708984375];
    return { ...llm, visionFile, visionShape, image: { width, height, rgba }, reference: indices.map((i, j) => [i, values[j]]) };
}

const glmFixtureTokens = [...byteSymbols, "[gMASK]", ...Object.values(glmSpecials)];

export function makeGlmFixture(flash, layers = flash ? 5 : 7) {
    const tokens = glmFixtureTokens;
    const bang = tokens.indexOf("!"), eos = tokens.indexOf(glmSpecials.eos);
    const shape = {
        ...(flash ? glmFlashShape : glmFullShape), layers, embedding: 256, vocab: tokens.length,
        heads: 1, keyWidth: 64, valueWidth: 32, rotary: flash ? 0 : 32, qRank: 32, kvRank: 32,
        indexHeads: 1, indexWidth: 32, indexTopK: flash ? 4 : 3, kdaHeads: 1, kdaWidth: 32,
        experts: 3, selected: 2, hidden: 256, dense: 256, denseLayers: 3,
    };
    const spec = glmLayouts(shape);
    const layouts = [...spec.head, ...spec.layers.flat()];
    const random = fixtureRandom();
    const data = layouts.map((spec) => {
        const { id, stride, dims } = spec;
        const data = packedWeights(spec, random);
        const view = new DataView(data.buffer);
        if (id === "token_embd") {
            for (let token = 0; token < dims[1]; token++) {
                view.setUint16(token * stride, encodeHalf(1 / 64), true);
                view.setInt8(token * stride + 2, token === bang ? -64 : 64);
            }
        } else if (id === "output_norm") {
            data.fill(0);
            view.setFloat32(0, 1, true);
        } else if (id === "output") {
            data.fill(0);
            view.setUint16(bang * stride, encodeHalf(1), true);
            view.setUint16(eos * stride, encodeHalf(1), true);
            view.setInt8(bang * stride + 2, 1);
            view.setInt8(eos * stride + 2, -1);
        } else if (id === "attn_output" || id === "kda_output" || id === "ffn_down" || id === "ffn_down_shexp") {
            data.fill(0, 0, stride);
        } else if (id === "ffn_down_exps") {
            for (let expert = 0; expert < shape.experts; expert++) {
                const row = expert * shape.embedding * stride;
                data.fill(0, row, row + stride);
            }
        }
        return data;
    });
    const { arch, draft } = shape;
    const kv = (key, type, ...value) => concat([text(key), u32(type), ...value]);
    const metadata = [
        kv("general.architecture", 8, text(arch)),
        kv("general.name", 8, text(flash ? "GLM-5.3-Flash" : "GLM-5.3")),
        kv(`${arch}.block_count`, 4, u32(layers + draft)),
        kv(`${arch}.nextn_predict_layers`, 4, u32(draft)),
        kv(`${arch}.context_length`, 4, u32(128)),
        kv("tokenizer.ggml.pre", 8, text("glm4")),
        kv("tokenizer.ggml.tokens", 9, u32(8), u64(tokens.length), ...tokens.map(text)),
        kv("tokenizer.ggml.merges", 9, u32(8), u64(0)),
        kv("tokenizer.ggml.bos_token_id", 4, u32(tokens.indexOf("[gMASK]"))),
        kv("tokenizer.ggml.eos_token_id", 4, u32(eos)),
        ...(flash ? [
            kv(`${arch}.trunk_block_count`, 4, u32(layers)),
            kv(`${arch}.layer_types`, 9, u32(4), u64(layers + draft),
                ...Array.from({ length: layers + draft }, (_, i) => u32(i < layers && isKda(shape, i) ? 0 : 1))),
        ] : []),
    ];
    return { file: fixtureGguf(layouts, data, metadata), shape, bang };
}

export function makeGlmVisionFixture() {
    const llm = makeGlmFixture(true);
    const imageIds = Object.fromEntries(["image", "imageStart", "imageEnd"].map((key) => [key, glmFixtureTokens.indexOf(glmSpecials[key])]));
    const visionShape = { dim: 32, hidden: 48, count: 24, heads: 2, embedding: llm.shape.embedding, mergerHidden: 64, imageIds };
    const { dim, hidden, count, heads, embedding, mergerHidden } = visionShape;
    const { stem, layers } = glmVisionLayouts(visionShape);
    const layouts = [...stem, ...layers.flat()];
    const random = fixtureRandom(), norms = new Set(["norm1", "norm2", "q_norm", "k_norm", "post_norm", "merger_norm"]);
    const weights = layouts.map((spec) => {
        const data = packedWeights(spec, random);
        if (norms.has(spec.id)) {
            const view = new DataView(data.buffer);
            for (let i = 0; i < data.length / 2; i++) view.setUint16(i * 2, 0x3f80 + (i * 13 % 31) - 16, true);
        }
        return data;
    });
    const fields = {
        embedding_length: dim, feed_forward_length: hidden, block_count: count, "attention.head_count": heads,
        projection_length: embedding, "projection.feed_forward_length": mergerHidden,
        patch_size: 14, temporal_patch_size: 2, spatial_merge_size: 2,
        image_token_id: imageIds.image, image_start_token_id: imageIds.imageStart, image_end_token_id: imageIds.imageEnd,
    };
    const visionFile = fixtureGguf(layouts.map((spec) => ({ ...spec, dims: spec.physicalShape ?? spec.dims })), weights, [
        concat([text("general.architecture"), u32(8), text("glm5-next-vision")]),
        ...Object.entries(fields).map(([key, value]) => concat([text(`glm5-next-vision.${key}`), u32(4), u32(value)])),
    ]);
    const width = 33, height = 17;
    const rgba = Uint8ClampedArray.from({ length: width * height * 4 }, (_, i) => i % 4 === 3 ? 255 : i * 37 % 256);
    // Scalar tower output with DS4's native patches and CUDA BF16 activation rounding.
    const reference = [
        [0, 0.004997007], [43, 0.000360634], [255, 0.002724117], [299, 0.000882479], [562, -0.005066629],
        [800, -0.009064725], [1013, 0.004231008], [1110, -0.000379367], [1299, -0.006718735],
        [1488, -0.004830274], [1535, 0.006378975],
    ];
    return { ...llm, visionFile, visionShape, image: { width, height, rgba }, budget: { minTokens: 3, maxTokens: 6 }, reference };
}

export function makeQwenFixture(flash38, depth = 4, embeddedEncoder) {
    const control = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
        "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"];
    const merges = [];
    const ordinary = [...byteSymbols];
    for (const word of ["user", "assistant", "system", "Reasoning", "Ġeffort", "Ġis", "Ġset", "Ġto", "Ġoff"]) {
        for (let i = 1; i < word.length; i++) {
            const wordPrefix = word.slice(0, i + 1);
            if (!ordinary.includes(wordPrefix)) {
                ordinary.push(wordPrefix);
                merges.push(`${word.slice(0, i)} ${word[i]}`);
            }
        }
    }
    const tokens = [...ordinary, ...control];
    const bang = tokens.indexOf("!"), eos = tokens.indexOf("<|im_end|>");
    const shape = {
        family: "qwen", variant: flash38 ? "qwen38" : "qwen35", name: flash38 ? "Qwen3.8 Flash Next" : "Qwen4-35B-A3B",
        layers: depth, embedding: 256, vocab: tokens.length, heads: 2, kvHeads: 2, width: 32, rotary: 8,
        expertCount: 3, selected: 2, hidden: flash38 ? 160 : 256, streams: 4, rank: 32,
        linearKeyHeads: 2, linearValueHeads: 4, linearWidth: 32, linearConv: 4,
        indexHeads: 2, indexWidth: 32, indexTopK: 4, interval: 4, pleLayer: 1,
        ngram: 3, ngramHeads: 2, pleConv: 4, ngramWidth: 64, pleEos: ordinary.length, ngramRows: 28,
    };
    const { head, layers } = qwenLayouts(shape);
    const layouts = [...head, ...layers.flatMap(({ specs, pairs }) => {
        const exclude = new Set(pairs.flatMap(({ whole, first, last }) =>
            flash38 ? [whole.name] : [first.name, last.name]));
        return specs.filter((s) => !exclude.has(s.name));
    })].map((spec) => {
        if (!spec.id.endsWith("_exps")) return spec;
        const type = flash38 ? (spec.id === "ffn_down_exps" ? Q2_K : IQ2_XXS) : Q4_K;
        const dims = spec.dimensionsByType?.get(type) ?? spec.dims;
        return { ...spec, type, dims, stride: flashRowBytes(type, dims[0]) };
    });
    const random = fixtureRandom();
    const data = layouts.map((spec) => {
        const { id, stride, dims } = spec;
        const data = packedWeights(spec, random);
        const view = new DataView(data.buffer);
        if (id === "token_embd") {
            for (let token = 0; token < dims[1]; token++) {
                view.setUint16(token * stride, token === bang ? 0xbf80 : 0x3f80, true);
            }
        } else if (id === "output") {
            data.fill(0);
            view.setUint16(bang * stride, 0x3f80, true);
            view.setUint16(eos * stride, 0xbf80, true);
        } else if (["attn_output", "ssm_out", "ffn_down_shexp", "ple_value"].includes(id)) {
            data.fill(0, 0, stride);
        } else if (id === "ffn_down_exps") {
            for (let expert = 0; expert < shape.expertCount; expert++) {
                const row = expert * shape.embedding * stride;
                data.fill(0, row, row + stride);
            }
        } else if (id === "ssm_a") {
            for (let i = 0; i < data.length; i += 4) view.setFloat32(i, -1, true);
        }
        return data;
    });
    const ints = {
        block_count: depth + 1, nextn_predict_layers: 1, context_length: 128, embedding_length: shape.embedding,
        "attention.head_count": shape.heads, "attention.head_count_kv": shape.kvHeads, "attention.key_length": shape.width,
        "attention.value_length": shape.width, "rope.dimension_count": shape.rotary,
        expert_count: shape.expertCount, expert_used_count: shape.selected, expert_feed_forward_length: shape.hidden,
        expert_shared_feed_forward_length: shape.hidden, "ssm.conv_kernel": shape.linearConv,
        "ssm.state_size": shape.linearWidth, "ssm.group_count": shape.linearKeyHeads,
        "ssm.time_step_rank": shape.linearValueHeads, "ssm.inner_size": shape.linearValueHeads * shape.linearWidth,
        full_attention_interval: shape.interval, "hyper_connection.count": shape.streams, "hyper_connection.low_rank": shape.rank,
        "attention.indexer.head_count": shape.indexHeads, "attention.indexer.key_length": shape.indexWidth,
        "attention.indexer.top_k": shape.indexTopK, "ple.ngram_size": shape.ngram, "ple.heads_per_ngram": shape.ngramHeads,
        "ple.conv_kernel": shape.pleConv, "ple.eos_token_id": shape.pleEos, embedding_length_per_layer_input: shape.ngramWidth,
    };
    const kv = (key, type, ...value) => concat([text(key), u32(type), ...value]);
    const float = (number) => {
        const bytes = new Uint8Array(4);
        new DataView(bytes.buffer).setFloat32(0, number, true);
        return bytes;
    };
    const array = (key, vals) => kv(`qwen4exp.${key}`, 9, u32(10), u64(vals.length), ...vals.map(u64));
    const metadata = [
        kv("general.architecture", 8, text("qwen4exp")),
        ...Object.entries(ints).map(([key, value]) => kv(`qwen4exp.${key}`, 4, u32(value))),
        kv("qwen4exp.rope.freq_base", 6, float(10000000)),
        kv("qwen4exp.attention.layer_norm_rms_epsilon", 6, float(1e-6)),
        array("attention.compress_ratios", [...Array.from({ length: depth }, (_, i) => qwenLinear(shape, i) ? 0 : 4), 4]),
        array("ple.layers", [1]), array("ple.layer_multipliers", [0xfffffffffffffff5n, 0x20000000000005n, 17]),
        array("ple.head_offsets", [0, 5, 12, 19]), array("ple.head_vocab_sizes", [5, 7, 7, 9]),
        kv("tokenizer.ggml.pre", 8, text(flash38 ? "qwen35" : "qwen4")),
        kv("tokenizer.ggml.tokens", 9, u32(8), u64(tokens.length), ...tokens.map(text)),
        kv("tokenizer.ggml.merges", 9, u32(8), u64(merges.length), ...merges.map(text)),
    ];
    if (embeddedEncoder) {
        const table = layouts.findIndex(({ id }) => id === "ngrams");
        layouts.push(...layouts.splice(table, 1));
        data.push(...data.splice(table, 1));
        return { file: new Blob([fixtureGguf(layouts, data, metadata), embeddedEncoder]), shape, bang };
    }
    return { file: fixtureGguf(layouts, data, metadata), shape, bang };
}

export function makeQwenVisionFixture(flash38) {
    const visionShape = { dim: 32, hidden: 48, count: 27, heads: 2, patch: 16, merge: 2, embedding: 256 };
    const { dim, hidden, count, heads, patch, merge, embedding } = visionShape;
    const { stem, layers } = qwenVisionLayouts(visionShape);
    const layouts = [...stem, ...layers.flat()].map((spec) => {
        const type = !flash38 || spec.type === F32 ? spec.type :
            spec.flattenInput || spec.id === "down" ? F16 : Q8_0;
        const dims = spec.id === "positions" ? [dim, 9] : spec.dims;
        return { ...spec, dims, type, stride: flashRowBytes(type, dims[0]) };
    });
    const random = fixtureRandom();
    const weights = layouts.map((spec) => {
        const data = packedWeights(spec, random);
        if (["ln1", "ln2", "post_ln"].includes(spec.id)) {
            const gain = new Float32Array(data.buffer);
            for (let i = 0; i < gain.length; i++) gain[i] = 1 + gain[i];
        }
        return data;
    });
    const directory = layouts.map((spec) => spec.flattenInput ? { ...spec, dims: [patch, patch, 3, dim] } : spec);
    const fields = { embedding_length: dim, feed_forward_length: hidden, block_count: count,
        "attention.head_count": heads, patch_size: patch, spatial_merge_size: merge, projection_dim: embedding };
    const encoder = fixtureGguf(directory, weights, [
        concat([text("general.architecture"), u32(8), text("clip")]),
        concat([text("clip.projector_type"), u32(8), text("qwen3vl_merger")]),
        ...Object.entries(fields).map(([key, value]) => concat([text(`clip.vision.${key}`), u32(4), u32(value)])),
    ]);
    const { file, shape, bang } = makeQwenFixture(flash38, 4, flash38 ? null : encoder);
    const width = 43, height = 27;
    const rgba = Uint8ClampedArray.from({ length: width * height * 4 }, (_, i) => i % 4 === 3 ? 255 : i * 37 % 256);
    // Independent scalar tower run on the native DS4 preprocessor's patches.
    const indices = [0, 43, 255, 299, 562, 800, 1013, 1110, 1299, 1488, 1667, 1920, 2047];
    const values = flash38
        ? [-0.114290819, 0.213232428, -0.053372171, 0.231789544, 0.195477694, 0.047091078, -0.203293607,
            -0.085942820, 0.228165671, 0.270337343, 0.195587590, -0.107497051, -0.061815608]
        : [-0.019782839, 0.150833100, 0.224326059, 0.152297243, 0.270105809, -0.011659226, 0.030664520,
            -0.226049379, -0.019409906, -0.236504942, 0.064747371, 0.086717211, 0.188213632];
    return { file, shape, bang, encoder, visionShape, visionFile: flash38 ? encoder : undefined, image: { width, height, rgba },
        budget: { minTokens: 6, maxTokens: 12 }, reference: indices.map((i, j) => [i, values[j]]) };
}

export function makeMistralFixture(flash, pattern = "M-M*EMEM-", { mtp } = {}) {
    const control = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
        "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[THINK]", "[/THINK]", "[IMG]", "[IMG_BREAK]", "[IMG_END]"];
    const tokens = [...control, ...byteSymbols];
    const bang = tokens.indexOf("!"), eos = 2;
    const generated = [..."!xyzrs"].map((s) => tokens.indexOf(s));
    const outputIds = [...generated, eos], markerWidth = outputIds.length;
    const blocks = mistralBlocks(pattern);
    const shape = {
        family: "mistral5", variant: flash ? "flash" : "nano", name: flash ? "Mistral 5 Flash" : "Mistral 5 Nano",
        blocks, layers: blocks.length, embedding: 256, vocab: tokens.length, streams: 3, heads: 2, kvHeads: 1,
        width: 32, hidden: 256, dense: 256, experts: 3, selected: 2, latent: 256,
        qkHeads: flash ? 1 : 2, valueHeads: 2, qkWidth: 32, valueHeadWidth: 32, householder: 3, conv: 4,
        indexHeads: flash ? 2 : 1, indexWidth: 32, indexTopK: 4,
    };
    const { head, layers } = mistralLayouts(shape);
    const draft = mtp && mistralMtpLayouts(shape);
    const predictor = draft ? [...draft.base, ...(mtp === "dense" ? draft.dense :
        [...draft.attention, ...draft.indexer, ...draft.moe, ...(flash ? [] : draft.shortcut)])] : [];
    const layouts = [...head, ...layers.flat(), ...predictor].map((spec) => {
        if (spec.name === "mtp.ffn_gate_inp.weight") return { ...spec, type: F32, stride: flashRowBytes(F32, shape.embedding) };
        if (!spec.id.endsWith("_exps")) return spec;
        const type = spec.id === "ffn_down_exps" ? Q2_K : flash ? IQ2_XXS : MXFP4;
        return { ...spec, type, stride: flashRowBytes(type, spec.dims[0]) };
    });
    const random = fixtureRandom();
    const data = layouts.map((spec) => {
        const { id, stride, dims } = spec;
        const data = packedWeights(spec, random);
        const view = new DataView(data.buffer);
        if (id === "token_embd") {
            for (let token = 0; token < dims[1]; token++) {
                view.setUint16(token * stride, encodeHalf(1 / 64), true);
                if (mtp) {
                    data.fill(0, token * stride + 2, token * stride + 2 + markerWidth);
                    view.setInt8(token * stride + 2 + generated.indexOf(token) + 1, 64);
                } else view.setInt8(token * stride + 2, token === bang ? -64 : 64);
            }
        } else if (id === "output_norm") {
            data.fill(0);
            for (let i = 0; i < (mtp ? shape.embedding : 1); i++) view.setFloat32(i * 4, 1, true);
        } else if (id === "output") {
            data.fill(0);
            for (const [i, token] of (mtp ? outputIds : [bang, eos]).entries()) {
                view.setUint16(token * stride, encodeHalf(1), true);
                view.setInt8(token * stride + 2 + (mtp ? i : 0), mtp || i === 0 ? 1 : -1);
            }
        } else if (id === "eh_proj") {
            // Predict the target transition, except y -> x instead of z.
            data.fill(0, 0, markerWidth * stride);
            for (const [input, output] of [0, 1, 2, 1, 4, 5, 6].entries()) {
                view.setUint16(output * stride, encodeHalf(1), true);
                view.setInt8(output * stride + 2 + input, 1);
            }
        } else if (["enorm", "hnorm", "shared_head_norm"].includes(id)) {
            for (let i = 0; i < data.length; i += 4) view.setFloat32(i, 1, true);
        } else if (["gdp_out", "attn_output", "ffn_down", "ffn_down_shexp", "moe_up_proj"].includes(id)) {
            data.fill(0, 0, stride * (mtp ? markerWidth : 1));
            if (mtp && !spec.name.startsWith("mtp.") && id === "gdp_out") {
                view.setUint16(markerWidth * stride, encodeHalf(1 / 8), true);
            }
        }
        return data;
    });
    const kv = (key, type, ...value) => concat([text(key), u32(type), ...value]);
    const float = (number) => {
        const bytes = new Uint8Array(4);
        new DataView(bytes.buffer).setFloat32(0, number, true);
        return bytes;
    };
    const ints = {
        block_count: shape.layers, embedding_length: shape.embedding, feed_forward_length: shape.dense,
        context_length: 128, "attention.head_count": shape.heads, "attention.head_count_kv": shape.kvHeads,
        "attention.key_length": shape.width, "attention.value_length": shape.width, "wide_residual.count": shape.streams,
        "gdp.qk_head_count": shape.qkHeads, "gdp.v_head_count": shape.valueHeads, "gdp.qk_head_dim": shape.qkWidth,
        "gdp.v_head_dim": shape.valueHeadWidth, "gdp.conv_kernel": shape.conv, "gdp.num_householder": shape.householder,
        expert_count: shape.experts, expert_used_count: shape.selected, expert_shared_count: 1,
        expert_latent_dim: shape.latent, expert_feed_forward_length: shape.hidden,
        "dsa.head_count": shape.indexHeads, "dsa.head_dim": shape.indexWidth, "dsa.top_k": shape.indexTopK,
        ...(mtp ? { nextn_predict_layers: 1 } : {}),
    };
    const scalars = { "attention.layer_norm_rms_epsilon": 1e-5, "wide_residual.max_forget": 0.1,
        "gdp.decay_lower_bound": -4, expert_weight_scale: 3.16, squared_relu_tanh_clamp_scale: 16 };
    const metadata = [
        kv("general.architecture", 8, text("mistral5")),
        kv("mistral5.hybrid_layer_pattern", 8, text(pattern)),
        kv("mistral5.router_bias_space", 8, text(flash ? "logit" : "score")),
        ...Object.entries(ints).map(([key, value]) => kv(`mistral5.${key}`, 4, u32(value))),
        ...Object.entries(scalars).map(([key, value]) => kv(`mistral5.${key}`, 6, float(value))),
        kv("tokenizer.ggml.pre", 8, text("tekken")),
        kv("tokenizer.ggml.tekken_special_count", 4, u32(control.length)),
        kv("tokenizer.ggml.bos_token_id", 4, u32(1)),
        kv("tokenizer.ggml.eos_token_id", 4, u32(eos)),
        kv("tokenizer.ggml.tokens", 9, u32(8), u64(tokens.length), ...tokens.map(text)),
    ];
    return { file: fixtureGguf(layouts, data, metadata), shape, bang };
}

export function makeMistralVisionFixture() {
    const textModel = makeMistralFixture(false);
    const shape = { dim: 32, hidden: 64, count: 2, heads: 2, patch: 2, merge: 2, maxSide: 16, embedding: textModel.shape.embedding };
    const { stem, layers } = mistralVisionLayouts(shape);
    const layouts = [...stem, ...layers.flat()].map((spec) => {
        const type = spec.id === "patch_conv" ? F32 : spec.id === "proj2" || spec.id === "attn_v" ? Q8_0 : spec.type;
        return { ...spec, type, stride: flashRowBytes(type, spec.dims[0]) };
    });
    const random = fixtureRandom();
    const tensors = layouts.map((spec) => {
        const data = packedWeights(spec, random);
        if (spec.id === "ln_pre") new Float32Array(data.buffer).fill(1);
        return data;
    });
    const scalars = {
        embedding_length: shape.dim, feed_forward_length: shape.hidden, block_count: shape.count,
        "attention.head_count": shape.heads, patch_size: shape.patch, spatial_merge_size: shape.merge,
        image_size: shape.maxSide, projection_dim: shape.embedding, use_img_breaks: 1,
    };
    const encoder = fixtureGguf(layouts, tensors, [
        concat([text("general.architecture"), u32(8), text("mistral5-vision")]),
        ...Object.entries(scalars).map(([key, value]) => concat([text(`mistral5.vision.${key}`), u32(4), u32(value)])),
    ]);
    const padding = (65536 - textModel.file.size % 65536) % 65536;
    const file = new Blob([textModel.file, new Uint8Array(padding), encoder]);
    const width = 23, height = 17;
    const rgba = Uint8ClampedArray.from({ length: width * height * 4 }, (_, i) => (i % 4 === 3 ? 255 : i * 37 % 256));
    // Samples from DS4's scalar image encoder with the same decoded weights and pixels.
    const reference = [
        [0, 0.152084902], [39, -0.050477885], [254, -0.224647626], [328, -0.206554934],
        [603, 0.049792171], [931, -0.047277037], [1232, 0.224913105], [1541, 0.071316727],
        [1774, 0.012616817], [2171, 0.020670790], [2495, 0.105047479], [2712, 0.070414349], [3071, 0.101365335],
    ];
    return { ...textModel, file, textFile: textModel.file, encoder, image: { width, height, rgba }, reference };
}
