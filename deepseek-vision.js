import { rms, sigmoid } from "./flash-layer.js";
import { BF16, F32 } from "./flash-kernels.js";
import { readGguf } from "./gguf.js";
import { bf16, gelu, roundEven } from "./numeric.js";
import { checkRgbaImage, maxImagePixels, maxImageSide, resizeRgbBicubic } from "./vision-image.js";
import { projectVisionQkv, visionElementLimit, visionPhases, visionRows } from "./vision-kernels.js";
import { bindWeights, weightLayout } from "./weight-layout.js";

export const deepSeekVisionExpRevision = "e46e16bf6035c6f317eb2ac7458eb0362926d402";
export const v41ImageMarker = "<\uff5cdeepseek_image\uff5c>";
const v41ImageToken = 129264;
export const deepSeekImageType = Object.freeze({ start: 0, pad: 1, image: 2, newline: 3, end: 4 });
const patch = 14, merge = 3, factor = patch * merge;
const tower = { dim: 1024, hidden: 2816, heads: 16, count: 32 };
const keys = {
    dim: "embedding_length", hidden: "feed_forward_length", heads: "attention.head_count", count: "block_count",
    embedding: "projection_length", languageLayers: "language.block_count", experts: "language.expert_count",
    minPixels: "image.min_pixels", maxTokens: "image.max_tokens", maxAspect: "image.max_width_height_ratio",
};
const prefix = "deepseek4-vision.";
const metadataSpec = {
    "general.architecture": "text",
    "general.source.revision": "text",
    [prefix + "checkpoint_variant"]: "text",
    [prefix + "attention.layer_norm_rms_epsilon"]: "float",
    ...Object.fromEntries([...Object.values(keys), "patch_size", "downsample_ratio", "image.token_id"]
        .map((key) => [prefix + key, "integer"])),
};
const f32 = Math.fround;
const epsilon = f32(1e-6);

export function deepSeekVisionLayouts({ dim, hidden, count, embedding, languageLayers, experts }, v41) {
    const tensor = (id, name, ...dims) => weightLayout(id, name, BF16, dims);
    const stem = [
        tensor("patch", "vision.patch_embed.proj.weight", 3 * patch ** 2, dim),
        tensor("patch_bias", "vision.patch_embed.proj.bias", dim),
        tensor("post_norm", "vision.norm.weight", dim),
        tensor("align1", "aligner.w1.weight", merge ** 2 * dim, embedding),
        tensor("align1_bias", "aligner.w1.bias", embedding),
        tensor("align2", "aligner.w2.weight", embedding, embedding),
        tensor("align2_bias", "aligner.w2.bias", embedding),
        ...Object.keys(deepSeekImageType).filter((key) => key !== "image" && (!v41 || key !== "pad"))
            .map((key) => tensor(`image_${key}`, `image_${key}`, embedding)),
    ];
    const layers = Array.from({ length: count }, (_, i) => {
        const base = `vision.blocks.${i}.`;
        return [
            tensor("norm1", base + "norm1.weight", dim),
            tensor("qkv", base + "attn.wqkv.weight", dim, 3 * dim),
            tensor("qkv_bias", base + "attn.wqkv.bias", 3 * dim),
            tensor("proj", base + "attn.wo.weight", dim, dim),
            tensor("proj_bias", base + "attn.wo.bias", dim),
            tensor("norm2", base + "norm2.weight", dim),
            tensor("up_gate", base + "mlp.w1.weight", dim, 2 * hidden),
            tensor("down", base + "mlp.w2.weight", hidden, dim),
        ];
    });
    const biases = v41 ? [] : Array.from({ length: languageLayers }, (_, i) =>
        weightLayout(`router${i}`, `layers.${i}.ffn.gate.bias_vl`, F32, [experts]));
    return { stem, layers, biases };
}

export async function loadDeepSeekVision(file, model, testShape) {
    const { variant } = model.shape;
    const v41 = variant === "v41";
    if (!v41 && variant !== "vision-exp") {
        throw new Error("This DeepSeek GGUF is text-only. Use V4 Flash Vision Experimental or V4.1 Flash for images.");
    }
    if (!file) throw new Error(`Select the matching ${model.name} encoder under Separate vision GGUF.`);
    if (v41 && !model.visualRouting) throw new Error("The V4.1 language GGUF is missing its visual router biases.");
    const shape = { ...tower, minPixels: v41 ? 295936 : 147456, maxTokens: v41 ? 1024 : 384, maxAspect: v41 ? 0 : 8,
        ...testShape, embedding: model.shape.embedding, languageLayers: model.layers.length, experts: model.shape.experts };
    let layouts;
    const { tensors } = await readGguf(file, (metadata) => {
        const revision = metadata.get("general.source.revision"), get = (key) => metadata.get(prefix + key);
        if (metadata.get("general.architecture") !== "deepseek4-vision" || !revision || model.sourceRevision !== revision ||
            (!v41 && revision !== deepSeekVisionExpRevision) || get("checkpoint_variant") !== (v41 ? "v4.1-flash" : "vision-exp")) {
            throw new Error("DeepSeek vision encoder does not match the language checkpoint revision.");
        }
        if (Object.entries(keys).some(([key, value]) => shape[key] !== get(value)) ||
            patch !== get("patch_size") || merge !== get("downsample_ratio") || epsilon !== get("attention.layer_norm_rms_epsilon")) {
            throw new Error("Invalid DeepSeek vision encoder dimensions or preprocessing metadata.");
        }
        if (v41) {
            const imageToken = testShape?.imageToken ?? v41ImageToken;
            if (imageToken !== get("image.token_id") || model.tokens[imageToken] !== v41ImageMarker) {
                throw new Error("V4.1 vision token does not match the language tokenizer.");
            }
        }
        layouts = deepSeekVisionLayouts(shape, v41);
        return [...layouts.stem, ...layouts.layers.flat(), ...layouts.biases];
    }, metadataSpec);
    return { shape, v41, stem: bindWeights(tensors, layouts.stem, "DeepSeek vision projector"),
        routing: bindWeights(tensors, layouts.biases, "DeepSeek visual routing"),
        layers: layouts.layers.map((specs, i) => bindWeights(tensors, specs, `DeepSeek vision block ${i}`)) };
}

function tokenCount(height, width, v41) {
    if (v41) return height * (width + 1) + 2;
    const padded = height + height % 2, row = width + 1;
    return padded * row + 2 + ((padded / 2 * row) % 2) * 2;
}

function solveResize(height, width, budget, v41) {
    const aspect = height / width;
    const sampleW = Math.sqrt((budget - 2) / aspect + 0.25) - 0.5, sampleH = sampleW * aspect;
    const minH = v41 ? 1 : 2;
    if (sampleW < 1) {
        const h = Math.floor(Math.floor((budget - 2) / 2) / minH) * minH;
        return h ? [h * factor, factor] : null;
    }
    if (sampleH < minH) {
        const w = Math.floor((budget - 2) / minH) - 1;
        return w > 1 ? [minH * factor, w * factor] : null;
    }
    const h = Math.floor(sampleH / minH) * minH, w = Math.floor(sampleW);
    const scale = Math.min(w * factor / width, h * factor / height);
    return [Math.floor(height * scale / patch) * patch, Math.floor(width * scale / patch) * patch];
}

export function deepSeekVisionPatches(image, v41, minPixels = v41 ? 295936 : 147456) {
    checkRgbaImage(image);
    const { width, height } = image;
    let plannedWidth = v41 ? width : Math.min(width, 8 * height), plannedHeight = height;
    if (plannedWidth * plannedHeight < minPixels) {
        const scale = Math.sqrt(minPixels / (plannedWidth * plannedHeight));
        plannedWidth = Math.max(1, Math.floor(plannedWidth * scale));
        plannedHeight = Math.max(1, Math.floor(plannedHeight * scale));
    }
    let w = Math.ceil(plannedWidth / patch) * patch, h = Math.ceil(plannedHeight / patch) * patch;
    const max = v41 ? 1024 : 381;
    for (let budget = max; tokenCount(Math.ceil(h / factor), Math.ceil(w / factor), v41) > max; budget--) {
        const result = budget > 4 && solveResize(plannedHeight, plannedWidth, budget, v41);
        if (!result?.[0] || !result[1]) throw new Error("Unable to fit image within the DeepSeek vision token budget.");
        [h, w] = result;
    }
    if (w > maxImageSide || h > maxImageSide || w * h > maxImagePixels) throw new Error("DeepSeek's resized image exceeds browser limits.");
    const scale = Math.min(w / width, h / height);
    const stretch = !v41 && width >= 8 * height;
    const cw = stretch ? w : Math.max(1, Math.min(w, roundEven(width * scale)));
    const ch = stretch ? h : Math.max(1, Math.min(h, roundEven(height * scale)));
    const dx = roundEven((w - cw) / 2), dy = roundEven((h - ch) / 2);
    const rgb = resizeRgbBicubic(image, cw, ch), patches = new Float32Array(w * h * 3);
    const norm = Float32Array.from({ length: 256 }, (_, i) => f32(i / 127.5) - 1);
    const cols = w / patch, rows = h / patch;
    let out = 0;
    for (let row = 0; row < rows; row++) {
        for (let col = 0; col < cols; col++) {
            for (let channel = 0; channel < 3; channel++) {
                for (let py = 0; py < patch; py++) {
                    const y = row * patch + py - dy;
                    for (let px = 0; px < patch; px++) {
                        const x = col * patch + px - dx;
                        const level = x >= 0 && x < cw && y >= 0 && y < ch ? rgb[(y * cw + x) * 3 + channel] : 127;
                        patches[out++] = norm[level];
                    }
                }
            }
        }
    }
    return { patches, cols, rows, contentWidth: cw, contentHeight: ch };
}

export function deepSeekMergePatches(input, dim, cols, rows) {
    const outCols = Math.ceil(cols / merge), outRows = Math.ceil(rows / merge);
    const merged = new Float32Array(outCols * outRows * dim * merge ** 2);
    let out = 0;
    for (let y = 0; y < outRows; y++) {
        for (let x = 0; x < outCols; x++) {
            for (let c = 0; c < dim; c++) {
                for (let dy = 0; dy < merge; dy++) {
                    for (let dx = 0; dx < merge; dx++) {
                        const py = y * merge + dy, px = x * merge + dx;
                        merged[out++] = py < rows && px < cols ? input[(py * cols + px) * dim + c] : 0;
                    }
                }
            }
        }
    }
    return merged;
}

export function deepSeekImageLayout(cols, rows, position, v41) {
    const { start, pad, image, newline, end } = deepSeekImageType;
    if (!Number.isSafeInteger(rows) || !Number.isSafeInteger(cols) || rows < 1 || cols < 1 ||
        tokenCount(rows, cols, v41) + (v41 ? 0 : 3 - position % 4) > (v41 ? 1024 : 384)) {
        throw new Error("DeepSeek image token layout exceeds its model limit.");
    }
    const tokens = [];
    if (!v41) for (let i = position % 4; i < 3; i++) tokens.push([pad]);
    const imageStart = position + tokens.length;
    tokens.push([start]);
    const step = v41 ? 1 : 2;
    for (let y = 0; y < rows; y += step) {
        for (let x = 0; x <= cols; x++) {
            for (let dy = 0; dy < step; dy++) {
                if (y + dy >= rows) tokens.push([pad]);
                else if (x === cols) tokens.push([newline]);
                else tokens.push([image, (y + dy) * cols + x]);
            }
        }
    }
    if (!v41 && (Math.ceil(rows / 2) * (cols + 1)) % 2) tokens.push([pad], [pad]);
    tokens.push([end]);
    return { tokens, imageStart };
}

async function normRows(store, key, x) {
    const gain = await store.vector(key);
    for (let at = 0; at < x.length; at += gain.length) {
        x.set(rms(x.subarray(at, at + gain.length), gain, epsilon).map(bf16), at);
    }
    return x;
}

export async function encodeDeepSeekImage(kernels, encoder, image, { signal, onProgress } = {}) {
    signal?.throwIfAborted();
    const { v41, shape: { dim, heads, hidden, minPixels, languageLayers }, stem, layers } = encoder;
    const { patches, cols, rows } = deepSeekVisionPatches(image, v41, minPixels);
    if (cols * rows * Math.max(dim, hidden) > visionElementLimit) throw new Error("Image exceeds browser vision capacity.");
    if (v41) for (let i = 0; i < patches.length; i++) patches[i] = bf16(patches[i]);
    const mul = (store, key, x) => kernels.matmul(store.tensor(key), x);
    const shift = (x, bias, activation = bf16) => x.map((v, i) => activation(v + bias[i % bias.length]));
    const residual = shift(await mul(stem, "patch", patches), await stem.vector("patch_bias"));
    const phases = visionPhases(cols, rows, dim / heads, false);
    for (const [i, layer] of layers.entries()) {
        signal?.throwIfAborted();
        onProgress?.(i + 1, layers.length);
        const input = await normRows(layer, "norm1", residual.slice());
        const [q, k, v] = await projectVisionQkv(kernels, layer.tensor("qkv"), input, await layer.vector("qkv_bias"),
            heads, phases, { roundBf16: true });
        const attended = (await kernels.attention(q, k, v, heads, dim / heads)).map(bf16);
        const proj = await mul(layer, "proj", attended), bias = await layer.vector("proj_bias");
        for (let j = 0; j < residual.length; j++) {
            const b = bias[j % dim];
            residual[j] = bf16(v41 ? bf16(proj[j] + b) + residual[j] : proj[j] + f32(b + residual[j]));
        }
        const ffn = await normRows(layer, "norm2", residual.slice());
        const packed = layer.tensor("up_gate");
        const gate = await kernels.matmul(visionRows(packed, 0, hidden), ffn);
        const up = await kernels.matmul(visionRows(packed, hidden, hidden), ffn);
        for (let j = 0; j < gate.length; j++) {
            const g = bf16(gate[j]), act = f32(g * sigmoid(g));
            gate[j] = bf16((v41 ? bf16(act) : act) * bf16(up[j]));
        }
        const down = await mul(layer, "down", gate);
        for (let j = 0; j < residual.length; j++) residual[j] = bf16(residual[j] + bf16(down[j]));
    }
    const merged = deepSeekMergePatches(await normRows(stem, "post_norm", residual), dim, cols, rows);
    const align = shift(await mul(stem, "align1", merged), await stem.vector("align1_bias"), (x) => bf16(gelu(bf16(x))));
    const data = shift(await mul(stem, "align2", align), await stem.vector("align2_bias"));
    if (data.some((value) => !Number.isFinite(value))) throw new Error("DeepSeek vision produced nonfinite image embeddings.");
    signal?.throwIfAborted();
    encoder.sentinels ??= await Promise.all(Object.keys(deepSeekImageType).map((name) =>
        name === "image" || (v41 && name === "pad") ? null : stem.vector(`image_${name}`)));
    encoder.visualBiases ??= v41 ? null : await Promise.all(Array.from({ length: languageLayers }, (_, i) =>
        encoder.routing.vector(`router${i}`)));
    signal?.throwIfAborted();
    return { data, cols: Math.ceil(cols / merge), rows: Math.ceil(rows / merge),
        sentinels: encoder.sentinels, visualBiases: encoder.visualBiases };
}
