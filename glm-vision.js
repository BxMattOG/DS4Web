import { rms, swiglu } from "./flash-layer.js";
import { BF16 } from "./flash-kernels.js";
import { readGguf } from "./gguf.js";
import { glmSpecials } from "./glm-tokenizer.js";
import { bf16, gelu } from "./numeric.js";
import { checkRgbaImage, merge2x2Coordinates, resizeRgbBicubic } from "./vision-image.js";
import { layerNormRows, projectVisionQkv, visionElementLimit, visionPhases } from "./vision-kernels.js";
import { bindWeights, weightLayout } from "./weight-layout.js";

const prefix = "glm5-next-vision.";
const nativeShape = { dim: 1024, hidden: 4096, heads: 16, count: 24, embedding: 4096, mergerHidden: 10240 };
const fields = {
    dim: "embedding_length", hidden: "feed_forward_length", count: "block_count", heads: "attention.head_count",
    embedding: "projection_length", mergerHidden: "projection.feed_forward_length",
};
const imageFields = { image: "image_token_id", imageStart: "image_start_token_id", imageEnd: "image_end_token_id" };
const nativeImageIds = { image: 154854, imageStart: 154830, imageEnd: 154831 };
const patch = 14, temporal = 2, merge = 2, channels = 3;
const constants = { patch_size: patch, temporal_patch_size: temporal, spatial_merge_size: merge };
const metadataSpec = {
    "general.architecture": "text",
    ...Object.fromEntries([...Object.values(fields), ...Object.values(imageFields), ...Object.keys(constants)]
        .map((key) => [prefix + key, "integer"])),
};
const f32 = Math.fround;
const epsilon = f32(1e-5);
const clipMean = [0.48145466, 0.4578275, 0.40821073].map(f32);
const clipStd = [0.26862954, 0.26130258, 0.27577711].map(f32);
const normalization = clipMean.map((m, c) => Float32Array.from({ length: 256 },
    (_, i) => f32(f32(i / 255) - m) / clipStd[c]));

export function glmVisionLayouts({ dim, hidden, count, heads, embedding, mergerHidden }) {
    const weight = (id, name, dims) => weightLayout(id, `model.visual.${name}`, BF16, dims);
    const conv = (id, name, input, output) => ({
        ...weight(id, `${name}.weight`, [input.reduce((a, b) => a * b), output]),
        flattenInput: true, physicalShape: [...input, output],
    });
    const linear = (id, name, cols, rows) =>
        [weight(id, `${name}.weight`, [cols, rows]), weight(`${id}_bias`, `${name}.bias`, [rows])];
    const stem = [
        conv("patch", "patch_embed.proj", [patch, patch, temporal, channels], dim),
        weight("patch_bias", "patch_embed.proj.bias", [dim]),
        weight("post_norm", "post_layernorm.weight", [dim]),
        conv("downsample", "downsample", [merge, merge, dim], embedding),
        weight("downsample_bias", "downsample.bias", [embedding]),
        weight("merger", "merger.proj.weight", [embedding, embedding]),
        weight("merger_norm", "merger.post_projection_norm.weight", [embedding]),
        weight("merger_norm_bias", "merger.post_projection_norm.bias", [embedding]),
        weight("gate", "merger.gate_proj.weight", [embedding, mergerHidden]),
        weight("up", "merger.up_proj.weight", [embedding, mergerHidden]),
        weight("down", "merger.down_proj.weight", [mergerHidden, embedding]),
    ];
    const layers = Array.from({ length: count }, (_, i) => {
        const block = `blocks.${i}.`;
        return [
            weight("norm1", block + "norm1.weight", [dim]),
            ...linear("qkv", block + "attn.qkv", dim, 3 * dim),
            weight("q_norm", block + "attn.q_norm.weight", [dim / heads]),
            weight("k_norm", block + "attn.k_norm.weight", [dim / heads]),
            ...linear("proj", block + "attn.proj", dim, dim),
            weight("norm2", block + "norm2.weight", [dim]),
            ...linear("gate", block + "mlp.gate_proj", dim, hidden),
            ...linear("up", block + "mlp.up_proj", dim, hidden),
            ...linear("down", block + "mlp.down_proj", hidden, dim),
        ];
    });
    return { stem, layers };
}

export async function loadGlmVision(file, model, testShape) {
    if (model.shape.arch !== "glm5-next") throw new Error("This GLM checkpoint does not support images. Select GLM 5.3 Flash.");
    if (!file) throw new Error("Select GLM-5.3-Flash-Vision-Encoder.gguf under Separate vision GGUF.");
    const shape = testShape ?? nativeShape;
    const ids = testShape?.imageIds ?? nativeImageIds;
    let layouts;
    const { tensors } = await readGguf(file, (metadata) => {
        if (metadata.get("general.architecture") !== "glm5-next-vision") {
            throw new Error("Expected the GLM 5.3 Flash vision encoder GGUF.");
        }
        const get = (key) => metadata.get(prefix + key);
        if (shape.embedding !== model.shape.embedding || Object.entries(fields).some(([key, name]) => get(name) !== shape[key]) ||
            Object.entries(constants).some(([key, value]) => get(key) !== value)) {
            throw new Error("GLM vision encoder dimensions or projection width do not match this checkpoint.");
        }
        if (Object.entries(imageFields).some(([key, name]) => get(name) !== ids[key] || model.tokens[ids[key]] !== glmSpecials[key])) {
            throw new Error("GLM vision image-token IDs do not match this checkpoint.");
        }
        layouts = glmVisionLayouts(shape);
        return [...layouts.stem, ...layouts.layers.flat()];
    }, metadataSpec);
    return { shape, stem: bindWeights(tensors, layouts.stem, "GLM vision projector"),
        layers: layouts.layers.map((specs, i) => bindWeights(tensors, specs, `GLM vision block ${i}`)) };
}

export function glmVisionPatches(image, { minTokens = 16, maxTokens = 8000 } = {}) {
    checkRgbaImage(image);
    if (!Number.isSafeInteger(minTokens) || !Number.isSafeInteger(maxTokens) || minTokens < 1 ||
        maxTokens < minTokens || maxTokens > 8000) throw new Error("Invalid GLM image token budget.");
    const { width, height } = image;
    const factor = patch * merge, minPixels = minTokens * factor ** 2, maxPixels = maxTokens * factor ** 2;
    const align = (n) => Math.ceil(n / factor) * factor;
    let w = align(width), h = align(height);
    if (w * h < minPixels) {
        const scale = Math.sqrt(minPixels / (width * height));
        w = align(Math.ceil(width * scale));
        h = align(Math.ceil(height * scale));
    }
    if (w * h > maxPixels) {
        let low = 1, high = height;
        w = h = factor;
        while (low <= high) {
            const size = Math.floor((low + high) / 2);
            const nextW = align(Math.max(1, Math.floor(width * size / height))), nextH = align(size);
            if (nextW * nextH <= maxPixels) {
                w = nextW;
                h = nextH;
                low = size + 1;
            } else high = size - 1;
        }
    }
    let scale = Math.min(w / width, h / height);
    if (width * height >= minPixels) scale = Math.min(1, scale);
    const contentWidth = Math.min(w, Math.max(1, Math.floor(width * scale)));
    const contentHeight = Math.min(h, Math.max(1, Math.floor(height * scale)));
    if (w * h * channels * temporal > visionElementLimit) throw new Error("Resized GLM image exceeds browser vision capacity.");
    const rgb = resizeRgbBicubic(image, contentWidth, contentHeight);
    const cols = w / patch, rows = h / patch, plane = patch ** 2;
    const patches = new Float32Array(w * h * channels * temporal);
    let out = 0;
    for (let i = 0; i < rows * cols; i++) {
        const [py, px] = merge2x2Coordinates(i, cols);
        for (let c = 0; c < channels; c++) {
            const table = normalization[c];
            const start = out;
            for (let dy = 0; dy < patch; dy++) {
                const y = py * patch + dy;
                for (let dx = 0; dx < patch; dx++) {
                    const x = px * patch + dx;
                    const level = y < contentHeight && x < contentWidth ? rgb[(y * contentWidth + x) * channels + c] : 0;
                    patches[out++] = table[level];
                }
            }
            // Both temporal slices of the patch consume the same still image.
            patches.copyWithin(out, start, out);
            out += plane;
        }
    }
    return { patches, cols, rows, contentWidth, contentHeight };
}

export function glmMergePatches(input, dim) {
    const result = new Float32Array(input.length);
    for (let i = 0; i < input.length; i += 4 * dim) {
        for (let c = 0; c < dim; c++) {
            for (let p = 0; p < 4; p++) result[i + c * 4 + p] = input[i + p * dim + c];
        }
    }
    return result;
}

function addBias(x, bias) {
    for (let i = 0; i < x.length; i++) x[i] += bias[i % bias.length];
    return x;
}

function addResidual(residual, update, bias) {
    for (let i = 0; i < residual.length; i++) residual[i] = update[i] + f32(bias[i % bias.length] + residual[i]);
}

async function normalize(store, name, x) {
    const w = await store.vector(name);
    const out = new Float32Array(x.length);
    for (let i = 0; i < out.length; i += w.length) out.set(rms(x.subarray(i, i + w.length), w, epsilon), i);
    return out;
}

// Match DS4's CUDA batched BF16 activations while preserving its small matvec path.
const activations = (x, width) => x.length > 8 * width ? x.map(bf16) : x;

async function feedForward(kernels, store, x, withBias, signal) {
    const gate = store.tensor("gate"), up = store.tensor("up"), down = store.tensor("down");
    const [gb, ub] = withBias ? await Promise.all([store.vector("gate_bias"), store.vector("up_bias")]) : [];
    const chunk = Math.floor(visionElementLimit / gate.rows) * gate.columns;
    const rounded = x.length > 8 * gate.columns;
    const out = new Float32Array(x.length);
    for (let i = 0; i < x.length; i += chunk) {
        signal?.throwIfAborted();
        const rows = x.subarray(i, i + chunk), input = rounded ? rows.map(bf16) : rows;
        const g = await kernels.matmul(gate, input), u = await kernels.matmul(up, input);
        const hidden = swiglu(gb ? addBias(g, gb) : g, ub ? addBias(u, ub) : u, 1, 10);
        out.set(await kernels.matmul(down, rounded ? hidden.map(bf16) : hidden), i);
    }
    return out;
}

export async function encodeGlmImage(kernels, encoder, image, { signal, onProgress, ...budget } = {}) {
    signal?.throwIfAborted();
    const { shape: { dim, heads, embedding }, stem, layers } = encoder;
    const { patches, cols, rows } = glmVisionPatches(image, budget);
    if (cols * rows * Math.max(dim, embedding / 4) > visionElementLimit) throw new Error("Image exceeds browser vision capacity.");
    const mul = (store, id, x) => {
        const tensor = store.tensor(id);
        return kernels.matmul(tensor, activations(x, tensor.columns));
    };
    const residual = addBias(await mul(stem, "patch", patches), await stem.vector("patch_bias"));
    const phases = visionPhases(cols, rows, dim / heads);
    for (const [i, layer] of layers.entries()) {
        signal?.throwIfAborted();
        onProgress?.(i + 1, layers.length);
        const input = await normalize(layer, "norm1", residual);
        const [bias, qGain, kGain] = await Promise.all(["qkv_bias", "q_norm", "k_norm"].map((name) => layer.vector(name)));
        const [q, k, v] = await projectVisionQkv(kernels, layer.tensor("qkv"), activations(input, dim), bias, heads, phases,
            { epsilon, qGain, kGain });
        const attention = await kernels.attention(q, k, v, heads, dim / heads);
        addResidual(residual, await mul(layer, "proj", attention), await layer.vector("proj_bias"));
        const ffn = await feedForward(kernels, layer, await normalize(layer, "norm2", residual), true, signal);
        addResidual(residual, ffn, await layer.vector("down_bias"));
    }
    const merged = glmMergePatches(await normalize(stem, "post_norm", residual), dim);
    const downsample = addBias(await mul(stem, "downsample", merged), await stem.vector("downsample_bias"));
    const [gain, bias] = await Promise.all(["merger_norm", "merger_norm_bias"].map((name) => stem.vector(name)));
    const hidden = layerNormRows(await mul(stem, "merger", downsample), gain, bias, epsilon);
    for (let i = 0; i < hidden.length; i++) hidden[i] = gelu(hidden[i]);
    const data = await feedForward(kernels, stem, hidden, false, signal);
    signal?.throwIfAborted();
    return { data, cols: cols / merge, rows: rows / merge };
}
