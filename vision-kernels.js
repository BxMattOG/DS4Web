import { BF16, F16, F32, flashRowBytes, iq2Grid, IQ2_XXS, MXFP4, Q2_K, Q4_0, Q4_1, Q4_K, Q8_0 } from "./flash-kernels.js";
import { createVectorDispatch, loadComputeShader, storageLimit, withStorageInputs } from "./gpu-dispatch.js";
import { bf16 } from "./numeric.js";
import { merge2x2Coordinates } from "./vision-image.js";
import { withWeightTile } from "./weight-cache.js";

export const visionMatrixTypes = [F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q2_K, Q4_K, IQ2_XXS, MXFP4];
export const visionHeadWidthLimit = 256;
export const visionElementLimit = 64 * 1024 * 1024;
const dispatchOps = 128 * 1024 * 1024;
const projectionTile = 8;
const f32 = Math.fround;

export function layerNormRows(input, gain, bias, eps) {
    const n = gain.length, out = new Float32Array(input.length);
    for (let i = 0; i < input.length; i += n) {
        let sum = 0, variance = 0;
        for (let j = 0; j < n; j++) sum += input[i + j];
        const mean = f32(sum / n);
        for (let j = 0; j < n; j++) variance += (input[i + j] - mean) ** 2;
        const scale = f32(1 / Math.sqrt(variance / n + eps));
        for (let j = 0; j < n; j++) out[i + j] = (input[i + j] - mean) * scale * gain[j] + bias[j];
    }
    return out;
}

export function visionPhases(cols, rows, width, windowOrder = true) {
    const quarter = width / 4, half = width / 2;
    const freq = Float32Array.from({ length: quarter }, (_, j) => 10000 ** (-2 * j / half));
    const cos = new Float32Array(cols * rows * half), sin = new Float32Array(cos.length);
    for (let i = 0; i < cols * rows; i++) {
        const [y, x] = windowOrder ? merge2x2Coordinates(i, cols) : [Math.floor(i / cols), i % cols];
        for (let j = 0; j < half; j++) {
            const angle = f32(j < quarter ? y * freq[j] : x * freq[j - quarter]);
            cos[i * half + j] = Math.cos(angle);
            sin[i * half + j] = Math.sin(angle);
        }
    }
    return { cos, sin };
}

export function visionRows(tensor, start, rows) {
    return { ...tensor, rows, cacheBase: tensor.cacheBase ?? tensor, cacheRowOffset: (tensor.cacheRowOffset ?? 0) + start,
        readRows: (row, count) => tensor.readRows(start + row, count) };
}

export async function projectVisionQkv(kernels, tensor, input, bias, heads, { cos, sin },
    { qGain, kGain, epsilon, roundBf16 = false } = {}) {
    const dim = tensor.rows / 3, width = dim / heads, half = width / 2;
    const result = [];
    // Project three row ranges so even a large image never needs a full packed QKV scratch buffer.
    for (const [part, gain] of [qGain, kGain, null].entries()) {
        const start = part * dim;
        const rows = await kernels.matmul(visionRows(tensor, start, dim), input);
        for (let i = 0; i < rows.length; i++) {
            const value = rows[i] + bias[start + i % dim];
            rows[i] = roundBf16 ? bf16(value) : value;
        }
        if (part < 2) {
            for (let i = 0; i < rows.length; i += dim) {
                const phase = i / dim * half;
                for (let h = i; h < i + dim; h += width) {
                    if (gain) {
                        let sum = 0;
                        for (let j = 0; j < width; j++) sum += rows[h + j] ** 2;
                        const inv = f32(1 / Math.sqrt(sum / width + epsilon));
                        for (let j = 0; j < width; j++) rows[h + j] *= f32(inv * gain[j]);
                    }
                    for (let j = 0; j < half; j++) {
                        const a = rows[h + j], b = rows[h + j + half], c = cos[phase + j], s = sin[phase + j];
                        const x = a * c - b * s, y = a * s + b * c;
                        rows[h + j] = roundBf16 ? bf16(x) : x;
                        rows[h + j + half] = roundBf16 ? bf16(y) : y;
                    }
                }
            }
        }
        result.push(rows);
    }
    return result;
}

function checkOutput(output) {
    if (output.some((v) => !Number.isFinite(v))) throw new Error("The vision encoder produced a nonfinite value.");
    return output;
}

export async function createVisionKernels(device, signal, weightCache) {
    const module = await loadComputeShader(device, new URL("./vision-kernels.wgsl", import.meta.url));
    const [multiply, attend] = await Promise.all([
        createVectorDispatch(device, module, "vision_project"),
        createVectorDispatch(device, module, "vision_attention"),
    ]);
    const storageBytes = storageLimit(device.limits);
    const groups = device.limits.maxComputeWorkgroupsPerDimension;
    return {
        async matmul(tensor, input) {
            const { columns, rows, type } = tensor;
            const tokens = input.length / columns;
            if (!(input instanceof Float32Array) || !Number.isInteger(tokens) || tokens < 1 ||
                tokens * rows > visionElementLimit || !visionMatrixTypes.includes(type)) {
                throw new Error("Invalid vision projection shape.");
            }
            const stride = flashRowBytes(type, columns);
            const tile = Math.min(rows, groups * projectionTile, Math.floor(Math.min(4 * 1024 * 1024, storageBytes) / stride));
            if (tile < 1) throw new Error("Vision projection exceeds WebGPU limits.");
            const output = new Float32Array(tokens * rows);
            for (let row = 0; row < rows; row += tile) {
                signal?.throwIfAborted();
                const n = Math.min(tile, rows - row);
                const batch = Math.min(groups * projectionTile, Math.floor(storageBytes / (4 * Math.max(columns, n))),
                    Math.max(projectionTile, Math.floor(dispatchOps / (columns * n))));
                if (batch < 1) throw new Error("Vision projection exceeds WebGPU limits.");
                const params = new Uint32Array([columns, n, type, stride]);
                const run = async (weights) => {
                    for (let i = 0; i < tokens; i += batch) {
                        signal?.throwIfAborted();
                        const t = Math.min(batch, tokens - i);
                        const result = checkOutput(await multiply(weights, input.subarray(i * columns, (i + t) * columns),
                            params, [Math.ceil(n / projectionTile), Math.ceil(t / projectionTile)], t * n, iq2Grid));
                        for (let j = 0; j < t; j++) output.set(result.subarray(j * n, (j + 1) * n), (i + j) * rows + row);
                    }
                };
                await withWeightTile(weightCache, tensor, row, n, n * stride, signal,
                    (packed) => ArrayBuffer.isView(packed) ? withStorageInputs(device, [packed], run) : run(packed));
            }
            return output;
        },
        async attention(query, keys, values, heads, width) {
            const stride = heads * width;
            const tokens = keys.length / stride;
            if (![query, keys, values].every((a) => a instanceof Float32Array) ||
                !Number.isInteger(heads) || heads < 1 || heads > groups || !Number.isInteger(width) ||
                width < 1 || width > visionHeadWidthLimit || !Number.isInteger(tokens) || tokens < 1 ||
                query.length !== keys.length || values.length !== keys.length || keys.byteLength > storageBytes) {
                throw new Error("Vision attention exceeds WebGPU limits or has an invalid shape.");
            }
            const output = new Float32Array(query.length);
            const batch = Math.min(groups, Math.max(1, Math.floor(dispatchOps / (tokens * stride))));
            const params = new Uint32Array([width, heads, tokens, 0]);
            signal?.throwIfAborted();
            await withStorageInputs(device, [keys, values], async (k, v) => {
                for (let i = 0; i < tokens; i += batch) {
                    signal?.throwIfAborted();
                    const n = Math.min(batch, tokens - i);
                    const result = await attend(k, query.subarray(i * stride, (i + n) * stride), params,
                        [n, heads], n * stride, v);
                    output.set(checkOutput(result), i * stride);
                }
            });
            return output;
        },
    };
}
