import { rms, sigmoid } from "./flash-layer.js";
import { BF16, F16, F32, flashRowBytes, MXFP4, Q4_0, Q4_1, Q8_0 } from "./flash-kernels.js";
import { appendedGguf, readGguf } from "./gguf.js";
import { gelu } from "./numeric.js";
import { checkRgbaImage, maxImageSide } from "./vision-image.js";
import { visionElementLimit, visionHeadWidthLimit, visionMatrixTypes } from "./vision-kernels.js";
import { bindWeights, weightLayout } from "./weight-layout.js";

const prefix = "mistral5.vision.";
const integers = {
    dim: "embedding_length", hidden: "feed_forward_length", count: "block_count", heads: "attention.head_count",
    patch: "patch_size", merge: "spatial_merge_size", maxSide: "image_size", embedding: "projection_dim",
};
const floats = {
    rope_theta: 10000, norm_eps: 1e-5,
    image_mean_r: 0.48145466, image_mean_g: 0.45782750, image_mean_b: 0.40821073,
    image_std_r: 0.26862954, image_std_g: 0.26130258, image_std_b: 0.27577711,
};
const metadataSpec = {
    "general.architecture": "text",
    ...Object.fromEntries([...Object.values(integers), "gelu_tanh", "use_img_breaks"].map((key) => [prefix + key, "integer"])),
    ...Object.fromEntries(Object.keys(floats).map((key) => [prefix + key, "float"])),
};

export function mistralVisionLayouts({ dim, hidden, count, patch, merge, embedding }) {
    const matrix = (id, key, cols, rows) => {
        const choices = visionMatrixTypes.filter((type) => type !== BF16 && (type === F32 || type === F16 ||
            cols % 256 === 0 || (cols % 32 === 0 && [Q4_0, Q4_1, Q8_0, MXFP4].includes(type))));
        return weightLayout(id, `${key}.weight`, BF16, [cols, rows], false, choices);
    };
    const vector = (id, key, n, optional = false, kind = "weight") => weightLayout(id, `${key}.${kind}`, F32, [n], optional);
    return {
        stem: [
            matrix("patch_conv", "v.patch_conv", 3 * patch * patch, dim),
            vector("ln_pre", "v.ln_pre", dim, true),
            vector("pre_proj_norm", "v.pre_proj_norm", dim, true),
            matrix("patch_merger", "v.patch_merger", dim * merge * merge, dim),
            matrix("proj0", "v.proj.0", dim, embedding), vector("proj0_bias", "v.proj.0", embedding, true, "bias"),
            matrix("proj2", "v.proj.2", embedding, embedding), vector("proj2_bias", "v.proj.2", embedding, true, "bias"),
        ],
        layers: Array.from({ length: count }, (_, i) => {
            const layer = `v.blk.${i}.`;
            return [
                vector("attn_norm", layer + "attn_norm", dim),
                ...["attn_q", "attn_k", "attn_v", "attn_out"].map((id) => matrix(id, layer + id, dim, dim)),
                vector("ffn_norm", layer + "ffn_norm", dim),
                matrix("ffn_gate", layer + "ffn_gate", dim, hidden), matrix("ffn_up", layer + "ffn_up", dim, hidden),
                matrix("ffn_down", layer + "ffn_down", hidden, dim),
            ];
        }),
    };
}

export async function loadMistralVision(textFile, embedding, encoderFile) {
    const file = encoderFile ?? await appendedGguf(textFile, 65536, flashRowBytes);
    if (!file) throw new Error("This Mistral GGUF has no built-in vision encoder. Select its matching vision GGUF.");
    let shape, layouts;
    const { tensors } = await readGguf(file, (metadata) => {
        if (metadata.get("general.architecture") !== "mistral5-vision") throw new Error("Expected a Mistral 5 vision encoder GGUF.");
        const get = (key) => metadata.get(prefix + key);
        shape = Object.fromEntries(Object.entries(integers).map(([field, key]) => [field, get(key)]));
        const { dim, heads, count, patch, merge, maxSide } = shape;
        const width = dim / heads;
        if (Object.values(shape).some((n) => !Number.isSafeInteger(n) || n < 1 || n > 65536) ||
            shape.embedding !== embedding || count > 64 || width % 4 !== 0 || width > visionHeadWidthLimit ||
            patch > 256 || merge > 32 || maxSide > maxImageSide || patch * merge > maxSide) {
            throw new Error("Invalid Mistral 5 vision dimensions or language-model projection width.");
        }
        const options = Object.fromEntries(Object.entries(floats).map(([key, value]) => [key, Math.fround(get(key) ?? value)]));
        const rgb = (name) => ["r", "g", "b"].map((ch) => options[`image_${name}_${ch}`]);
        Object.assign(shape, { width, theta: options.rope_theta, epsilon: options.norm_eps, mean: rgb("mean"), std: rgb("std"),
            tanh: Boolean(get("gelu_tanh")), breaks: Boolean(get("use_img_breaks") ?? 1) });
        if (Object.values(options).some((v) => !Number.isFinite(v)) || shape.theta <= 0 || shape.epsilon <= 0 ||
            shape.std.some((v) => v <= 0)) {
            throw new Error("Invalid Mistral 5 vision normalization or RoPE metadata.");
        }
        layouts = mistralVisionLayouts(shape);
        return [...layouts.stem, ...layouts.layers.flat()];
    }, metadataSpec);
    return {
        shape, stem: bindWeights(tensors, layouts.stem, "Mistral vision projector"),
        optional: new Set(layouts.stem.filter(({ optional, name }) => optional && tensors.has(name)).map(({ id }) => id)),
        layers: layouts.layers.map((specs, i) => bindWeights(tensors, specs, `Mistral vision block ${i}`)),
    };
}

export function mistralImagePatches({ width, height, rgba }, { patch, merge, maxSide, mean, std }) {
    checkRgbaImage({ width, height, rgba });
    const unit = patch * merge;
    const scale = Math.min(1, maxSide / Math.max(width, height));
    const resize = (n) => Math.min(Math.floor(maxSide / unit), Math.max(1, Math.floor((Math.round(n * scale) +
        Math.floor(unit / 2)) / unit))) * unit;
    const w = resize(width), h = resize(height);
    const cols = w / patch, rows = h / patch, area = patch * patch;
    if (w * h * 3 > visionElementLimit) throw new Error("Resized image exceeds browser vision capacity.");
    const patches = new Float32Array(w * h * 3);
    const coordinates = (size, original) => Array.from({ length: size }, (_, i) => {
        const x = (i + 0.5) * original / size - 0.5;
        const j = Math.floor(x);
        return [Math.max(0, j), Math.min(original - 1, j + 1), x - j];
    });
    const xs = coordinates(w, width), ys = coordinates(h, height);
    for (let y = 0; y < h; y++) {
        const [y0, y1, fy] = ys[y];
        for (let x = 0; x < w; x++) {
            const [x0, x1, fx] = xs[x];
            const offset = (Math.floor(y / patch) * cols + Math.floor(x / patch)) * 3 * area + (y % patch) * patch + x % patch;
            for (let c = 0; c < 3; c++) {
                const top = rgba[(y0 * width + x0) * 4 + c] * (1 - fx) + rgba[(y0 * width + x1) * 4 + c] * fx;
                const bot = rgba[(y1 * width + x0) * 4 + c] * (1 - fx) + rgba[(y1 * width + x1) * 4 + c] * fx;
                const pixel = Math.fround((top * (1 - fy) + bot * fy) / 255);
                patches[offset + c * area] = Math.fround(pixel - mean[c]) / std[c];
            }
        }
    }
    return { patches, cols, rows };
}

function rotate(q, k, { width, dim, theta }, cols, rows) {
    const half = width / 2, quarter = width / 4;
    const freq = Float32Array.from({ length: half }, (_, j) => 1 / theta ** (2 * j / width));
    for (let p = 0; p < cols * rows; p++) {
        for (let j = 0; j < half; j++) {
            const isCol = j >= quarter;
            const angle = isCol ? (p % cols) * freq[2 * (j - quarter) + 1] : Math.floor(p / cols) * freq[2 * j];
            const s = Math.sin(angle), c = Math.cos(angle);
            for (let at = p * dim + 2 * j; at < (p + 1) * dim; at += width) {
                for (const data of [q, k]) {
                    const a = data[at], b = data[at + 1];
                    data[at] = a * c - b * s;
                    data[at + 1] = a * s + b * c;
                }
            }
        }
    }
}

function normRows(data, gain, eps) {
    const width = gain.length;
    const out = new Float32Array(data.length);
    for (let i = 0; i < data.length; i += width) out.set(rms(data.subarray(i, i + width), gain, eps), i);
    return out;
}

function mergePatches(data, dim, cols, rows, merge) {
    const merged = new Float32Array(data.length);
    let dest = 0;
    for (let y = 0; y < rows; y += merge) {
        for (let x = 0; x < cols; x += merge) {
            for (let c = 0; c < dim; c++) {
                for (let dy = 0; dy < merge; dy++) {
                    for (let dx = 0; dx < merge; dx++) merged[dest++] = data[((y + dy) * cols + x + dx) * dim + c];
                }
            }
        }
    }
    return merged;
}

export async function encodeMistralImage(kernels, encoder, image, { signal, onProgress } = {}) {
    signal?.throwIfAborted();
    const { shape, stem, layers, optional } = encoder;
    const { patches, cols, rows } = mistralImagePatches(image, shape);
    const { dim, heads, width, epsilon, merge, embedding, breaks, tanh } = shape;
    if (cols * rows * dim > visionElementLimit) throw new Error("Image exceeds browser vision capacity.");
    const ffnTile = Math.floor(visionElementLimit / shape.hidden) * dim;
    const mul = (weights, name, input) => kernels.matmul(weights.tensor(name), input);
    const norm = async (weights, kind, input) => normRows(input, await weights.vector(kind), epsilon);
    let hidden = await mul(stem, "patch_conv", patches);
    if (optional.has("ln_pre")) hidden = await norm(stem, "ln_pre", hidden);
    for (const [i, layer] of layers.entries()) {
        signal?.throwIfAborted();
        onProgress?.(i + 1, layers.length);
        const input = await norm(layer, "attn_norm", hidden);
        const q = await mul(layer, "attn_q", input);
        const k = await mul(layer, "attn_k", input);
        rotate(q, k, shape, cols, rows);
        const v = await mul(layer, "attn_v", input);
        const attention = await kernels.attention(q, k, v, heads, width);
        const mix = await mul(layer, "attn_out", attention);
        for (let j = 0; j < hidden.length; j++) hidden[j] += mix[j];
        for (let start = 0; start < hidden.length; start += ffnTile) {
            const residual = hidden.subarray(start, start + ffnTile);
            const ffn = await norm(layer, "ffn_norm", residual);
            const gate = await mul(layer, "ffn_gate", ffn);
            const up = await mul(layer, "ffn_up", ffn);
            for (let j = 0; j < gate.length; j++) gate[j] *= sigmoid(gate[j]) * up[j];
            const down = await mul(layer, "ffn_down", gate);
            for (let j = 0; j < residual.length; j++) residual[j] += down[j];
        }
    }
    if (optional.has("pre_proj_norm")) hidden = await norm(stem, "pre_proj_norm", hidden);
    const merged = await mul(stem, "patch_merger", mergePatches(hidden, dim, cols, rows, merge));
    const middle = await mul(stem, "proj0", merged);
    const b0 = optional.has("proj0_bias") ? await stem.vector("proj0_bias") : null;
    for (let j = 0; j < middle.length; j++) middle[j] = gelu(Math.fround(middle[j] + (b0?.[j % embedding] ?? 0)), tanh);
    const data = await mul(stem, "proj2", middle);
    if (optional.has("proj2_bias")) {
        const b2 = await stem.vector("proj2_bias");
        for (let j = 0; j < data.length; j++) data[j] += b2[j % embedding];
    }
    if (data.some((v) => !Number.isFinite(v))) throw new Error("The vision encoder produced a nonfinite embedding.");
    signal?.throwIfAborted();
    return { data, cols: cols / merge, rows: rows / merge, breaks };
}
