import { BF16, F16, F32, flashRowBytes, Q8_0 } from "./flash-kernels.js";
import { appendedGguf, readGguf } from "./gguf.js";
import { gelu } from "./numeric.js";
import { qwenNgramTensor } from "./qwen-weights.js";
import { checkRgbaImage, maxImagePixels, maxImageSide, merge2x2Coordinates, resizeRgbBicubic } from "./vision-image.js";
import { layerNormRows, projectVisionQkv, visionElementLimit, visionPhases } from "./vision-kernels.js";
import { bindWeights, decodeDense, weightLayout } from "./weight-layout.js";

const prefix = "clip.vision.";
const keys = {
    dim: "embedding_length", hidden: "feed_forward_length", count: "block_count", heads: "attention.head_count",
    patch: "patch_size", merge: "spatial_merge_size", embedding: "projection_dim",
};
const metadataSpec = {
    "general.architecture": "text",
    "clip.projector_type": "text",
    ...Object.fromEntries(Object.values(keys).map((key) => [prefix + key, "integer"])),
    [prefix + "attention.layer_norm_epsilon"]: "float",
};
const f32 = Math.fround;

export function qwenVisionLayouts({ dim, hidden, count, patch, merge, embedding }) {
    const matrix = (id, name, input, output, patchConv = false) => ({
        ...weightLayout(id, name, BF16, [input, output], false,
            !patchConv && input % 32 === 0 ? [F32, F16, Q8_0] : [F32, F16]),
        ...(patchConv ? { flattenInput: true } : {}),
    });
    const vector = (id, name, width) => weightLayout(id, name, F32, [width]);
    const affine = (id, name, width) => [vector(id, `${name}.weight`, width), vector(`${id}_bias`, `${name}.bias`, width)];
    const linear = (id, name, input, output) =>
        [matrix(id, `${name}.weight`, input, output), vector(`${id}_bias`, `${name}.bias`, output)];
    const patchWidth = 3 * patch * patch, mergedWidth = dim * merge * merge;
    const stem = [
        matrix("patch0", "v.patch_embd.weight", patchWidth, dim, true),
        matrix("patch1", "v.patch_embd.weight.1", patchWidth, dim, true),
        vector("patch_bias", "v.patch_embd.bias", dim),
        { ...weightLayout("positions", "v.position_embd.weight", F32, [dim, 4]), minimumLastDim: true },
        ...affine("post_ln", "v.post_ln", dim),
        ...linear("merge0", "mm.0", mergedWidth, mergedWidth),
        ...linear("merge2", "mm.2", mergedWidth, embedding),
    ];
    const layers = Array.from({ length: count }, (_, i) => [
        ...affine("ln1", `v.blk.${i}.ln1`, dim),
        ...linear("qkv", `v.blk.${i}.attn_qkv`, dim, 3 * dim),
        ...linear("out", `v.blk.${i}.attn_out`, dim, dim),
        ...affine("ln2", `v.blk.${i}.ln2`, dim),
        ...linear("up", `v.blk.${i}.ffn_up`, dim, hidden),
        ...linear("down", `v.blk.${i}.ffn_down`, hidden, dim),
    ]);
    return { stem, layers };
}

export async function loadQwenVision(textFile, languageShape, encoderFile, testShape) {
    const { variant, embedding } = languageShape;
    let file = encoderFile;
    if (!file && variant === "qwen35") {
        file = await appendedGguf(textFile, undefined, flashRowBytes, qwenNgramTensor);
    }
    if (!file) {
        throw new Error(variant === "qwen38" ? "Select the separate Qwen3.8 Flash Next vision GGUF (mmproj)."
            : "This Qwen4 GGUF has no built-in vision encoder. Select its matching vision GGUF.");
    }
    let shape, layouts;
    const { tensors } = await readGguf(file, (metadata) => {
        if (metadata.get("general.architecture") !== "clip" || metadata.get("clip.projector_type") !== "qwen3vl_merger") {
            throw new Error("Expected a Qwen3-VL vision encoder GGUF (clip / qwen3vl_merger).");
        }
        shape = Object.fromEntries(Object.entries(keys).map(([field, key]) => [field, metadata.get(prefix + key)]));
        const expected = { dim: 1152, count: 27, heads: 16, patch: 16, ...testShape, embedding, merge: 2 };
        const { hidden, dim, heads } = shape;
        const epsilon = metadata.get(prefix + "attention.layer_norm_epsilon") ?? 1e-6;
        if (Object.entries(expected).some(([key, value]) => shape[key] !== value) ||
            !Number.isSafeInteger(hidden) || hidden < 1 || hidden > 16384 || dim / heads % 4 !== 0 ||
            !Number.isFinite(epsilon) || epsilon <= 0) {
            throw new Error("Qwen vision dimensions or projection width do not match this checkpoint.");
        }
        shape.epsilon = f32(epsilon);
        layouts = qwenVisionLayouts(shape);
        return [...layouts.stem, ...layouts.layers.flat()];
    }, metadataSpec);
    const stem = bindWeights(tensors, layouts.stem, "Qwen vision projector");
    const positions = stem.tensor("positions");
    const side = Math.sqrt(positions.rows);
    if (!Number.isInteger(side) || positions.rows * positions.columns > visionElementLimit) {
        throw new Error("Qwen vision position table must be square and fit in browser memory.");
    }
    if (stem.tensor("patch0").type !== stem.tensor("patch1").type) {
        throw new Error("Qwen temporal patch weights must use the same GGML type.");
    }
    return { shape, side, stem, layers: layouts.layers.map((specs, i) => bindWeights(tensors, specs, `Qwen vision block ${i}`)) };
}

export function qwenVisionPatches(image, patch, { minTokens = 64, maxTokens = 1024 } = {}) {
    checkRgbaImage(image);
    const { width, height } = image;
    if (Math.max(width, height) / Math.min(width, height) > 200) throw new Error("Qwen image aspect ratio must not exceed 200:1.");
    if (!Number.isSafeInteger(minTokens) || !Number.isSafeInteger(maxTokens) || minTokens < 1 || maxTokens < minTokens) {
        throw new Error("Invalid Qwen image token budget.");
    }
    const factor = 2 * patch;
    const minPixels = minTokens * factor ** 2, maxPixels = maxTokens * factor ** 2;
    const aligned = (x, round) => Math.max(factor, round(x / factor) * factor);
    let w = aligned(width, Math.round), h = aligned(height, Math.round);
    if (w * h > maxPixels) {
        const scale = Math.sqrt(width * height / maxPixels);
        w = aligned(width / scale, Math.floor);
        h = aligned(height / scale, Math.floor);
    } else if (w * h < minPixels) {
        const scale = Math.sqrt(minPixels / (width * height));
        w = aligned(width * scale, Math.ceil);
        h = aligned(height * scale, Math.ceil);
    }
    if (w > maxImageSide || h > maxImageSide || w * h > maxImagePixels || w * h * 3 > visionElementLimit) {
        throw new Error("Resized Qwen image exceeds browser vision capacity.");
    }
    const rgb = resizeRgbBicubic(image, w, h);
    const patches = new Float32Array(rgb.length);
    const cols = w / patch, rows = h / patch;
    const normalized = Float32Array.from({ length: 256 }, (_, i) => (f32(i / 255) - 0.5) * 2);
    let dst = 0;
    for (let i = 0; i < rows * cols; i++) {
        const [y, x] = merge2x2Coordinates(i, cols);
        for (let channel = 0; channel < 3; channel++) {
            for (let dy = 0; dy < patch; dy++) {
                const base = ((y * patch + dy) * w + x * patch) * 3 + channel;
                for (let dx = 0; dx < patch; dx++) patches[dst++] = normalized[rgb[base + dx * 3]];
            }
        }
    }
    return { patches, cols, rows };
}

async function readPositionTable(tensor, signal) {
    const { columns, rows } = tensor;
    const table = new Float32Array(columns * rows);
    const tile = Math.max(1, Math.floor(4 * 1024 * 1024 / (columns * 4)));
    for (let start = 0; start < rows; start += tile) {
        signal?.throwIfAborted();
        const count = Math.min(tile, rows - start);
        table.set(decodeDense(F32, await tensor.readRows(start, count), count * columns), start * columns);
    }
    if (table.some((x) => !Number.isFinite(x))) throw new Error("Qwen vision position table contains nonfinite values.");
    return table;
}

function addPatchPositions(out, tap, bias, table, side, cols, rows) {
    const dim = bias.length;
    for (let i = 0; i < cols * rows; i++) {
        const [y, x] = merge2x2Coordinates(i, cols);
        const sx = x * (side - 1) / (cols - 1), sy = y * (side - 1) / (rows - 1);
        const x0 = Math.floor(sx), x1 = Math.min(x0 + 1, side - 1);
        const y0 = Math.floor(sy), y1 = Math.min(y0 + 1, side - 1);
        const wx = f32(sx - x0), wy = f32(sy - y0);
        const a = (y0 * side + x0) * dim, b = (y0 * side + x1) * dim;
        const c = (y1 * side + x0) * dim, d = (y1 * side + x1) * dim;
        for (let j = 0; j < dim; j++) {
            const pos = (1 - wy) * ((1 - wx) * table[a + j] + wx * table[b + j]) +
                wy * ((1 - wx) * table[c + j] + wx * table[d + j]);
            const at = i * dim + j;
            out[at] = f32(f32(out[at] + tap[at]) + bias[j]) + f32(pos);
        }
    }
}

export async function encodeQwenImage(kernels, encoder, image, { signal, onProgress, ...budget } = {}) {
    signal?.throwIfAborted();
    const { shape: { dim, patch, merge, heads, hidden, epsilon }, stem, layers, side } = encoder;
    const { patches, cols, rows } = qwenVisionPatches(image, patch, budget);
    if (cols * rows * Math.max(dim, hidden) > visionElementLimit) throw new Error("Image exceeds browser vision capacity.");
    const width = dim / heads;
    const mul = (store, id, input) => kernels.matmul(store.tensor(id), input);
    const norm = async (store, id, x) =>
        layerNormRows(x, await store.vector(id), await store.vector(`${id}_bias`), epsilon);
    async function addResidual(out, store, id, add) {
        const bias = await store.vector(`${id}_bias`);
        for (let i = 0; i < out.length; i++) out[i] += f32(add[i] + bias[i % bias.length]);
    }
    async function activate(store, id, input, tanh) {
        const x = await mul(store, id, input), bias = await store.vector(`${id}_bias`);
        for (let i = 0; i < x.length; i++) x[i] = gelu(f32(x[i] + bias[i % bias.length]), tanh);
        return x;
    }

    encoder.positionTable ??= await readPositionTable(stem.tensor("positions"), signal);
    const residual = await mul(stem, "patch0", patches);
    addPatchPositions(residual, await mul(stem, "patch1", patches), await stem.vector("patch_bias"),
        encoder.positionTable, side, cols, rows);
    const phases = visionPhases(cols, rows, width);
    for (const [i, layer] of layers.entries()) {
        signal?.throwIfAborted();
        onProgress?.(i + 1, layers.length);
        const input = await norm(layer, "ln1", residual);
        const [q, k, v] = await projectVisionQkv(kernels, layer.tensor("qkv"), input, await layer.vector("qkv_bias"), heads, phases);
        const attention = await kernels.attention(q, k, v, heads, width);
        await addResidual(residual, layer, "out", await mul(layer, "out", attention));
        const ffn = await activate(layer, "up", await norm(layer, "ln2", residual), true);
        await addResidual(residual, layer, "down", await mul(layer, "down", ffn));
    }
    // Four adjacent patch rows form each merger input in the native order.
    const first = await activate(stem, "merge0", await norm(stem, "post_ln", residual), false);
    const data = await mul(stem, "merge2", first), bias = await stem.vector("merge2_bias");
    for (let i = 0; i < data.length; i++) data[i] += bias[i % bias.length];
    if (data.some((x) => !Number.isFinite(x))) throw new Error("Qwen vision produced a nonfinite embedding.");
    signal?.throwIfAborted();
    return { data, cols: cols / merge, rows: rows / merge };
}
