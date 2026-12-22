import { BF16, F16, F32, Q8_0 } from "./flash-kernels.js";
import { rms } from "./flash-layer.js";
import { readGguf } from "./gguf.js";
import { checkRgbaImage, resizeRgbBicubic } from "./vision-image.js";
import { bindWeights, weightLayout } from "./weight-layout.js";

export const gemmaMediaShape = Object.freeze({ patch: 48, pos: 1120, audio: 640, embedding: 3840, epsilon: Math.fround(1e-6) });

export function gemmaMediaLayouts({ patch, pos, audio, embedding: e }, vision, sound) {
    const pixels = patch * patch * 3;
    const v = (id, name, ...dims) => weightLayout(id, name, F32, dims);
    const p = (id, name, width) => weightLayout(id, name, BF16, [width, e], false,
        [F16, F32, ...(width % 32 === 0 ? [Q8_0] : [])]);
    return [
        ...(vision ? [
            v("pixels", "v.patch_embd.weight", pixels, e), v("bias", "v.patch_embd.bias", e),
            ...[pixels, e, e].flatMap((width, i) => [
                v(`norm${i}`, `v.patch_norm.${i + 1}.weight`, width),
                v(`offset${i}`, `v.patch_norm.${i + 1}.bias`, width),
            ]),
            v("position", "v.position_embd.weight", e, pos, 2),
            p("vision", "mm.input_projection.weight", e),
        ] : []),
        ...(sound ? [p("audio", "mm.a.input_projection.weight", audio)] : []),
    ];
}

export function gemmaMediaMetadata(shape, vision = true, audio = true) {
    return {
        "general.architecture": "clip",
        ...(vision ? { "clip.has_vision_encoder": true, "clip.vision.projector_type": "gemma4uv",
            "clip.vision.patch_size": shape.patch / 3, "clip.vision.projection_dim": shape.embedding,
            "clip.vision.embedding_length": shape.embedding, "clip.vision.block_count": 0,
            "clip.vision.attention.layer_norm_epsilon": shape.epsilon } : {}),
        ...(audio ? { "clip.has_audio_encoder": true, "clip.audio.projector_type": "gemma4ua",
            "clip.audio.embedding_length": shape.audio, "clip.audio.projection_dim": shape.embedding,
            "clip.audio.block_count": 0, "clip.audio.attention.layer_norm_epsilon": shape.epsilon } : {}),
    };
}

export async function loadGemmaMedia(file, vision, audio, shape = gemmaMediaShape) {
    if (!file) throw new Error("Select the Gemma 4 12B Unified mmproj GGUF to use media.");
    const expected = Object.entries(gemmaMediaMetadata(shape, vision, audio));
    const layouts = gemmaMediaLayouts(shape, vision, audio);
    const { tensors } = await readGguf(file, (metadata) => {
        for (const [key, value] of expected) if (metadata.get(key) !== value) {
            throw new Error(`Incompatible Gemma 4 12B media GGUF: ${key}.`);
        }
        return layouts;
    }, Object.fromEntries(expected.map(([key, value]) => [key, typeof value === "string" ? "text" :
        typeof value === "boolean" ? "boolean" : key.endsWith("epsilon") ? "float" : "integer"])));
    return { weights: bindWeights(tensors, layouts, "Gemma media projector"), shape };
}

export function gemmaImageSize(width, height, patch, budget) {
    const scale = Math.sqrt(budget / (width * height));
    const cols = Math.min(budget, Math.max(1, Math.floor(width * scale)));
    const rows = Math.max(1, Math.min(Math.floor(budget / cols), Math.floor(height * scale)));
    return [cols * patch, rows * patch];
}

function layerNormWithBias(row, scale, bias) {
    let mean = 0, variance = 0;
    for (const x of row) mean += x;
    mean /= row.length;
    for (const x of row) variance += (x - mean) ** 2;
    const inv = 1 / Math.sqrt(variance / row.length + 1e-5);
    return row.map((x, i) => (x - mean) * inv * scale[i] + bias[i]);
}

export async function encodeGemmaImage(kernels, projector, image, { budget = 280, signal, fitted = false } = {}) {
    checkRgbaImage(image);
    const { shape: { patch, pos, epsilon }, weights: w } = projector;
    const [width, height] = fitted ? [image.width, image.height] : gemmaImageSize(image.width, image.height, patch, budget);
    const cols = width / patch, rows = height / patch, plane = patch * patch;
    if (!Number.isInteger(cols) || !Number.isInteger(rows) || cols > pos || rows > pos || cols * rows > budget) {
        throw new Error("Gemma image grid exceeds the patch or positional-embedding budget.");
    }
    const imageRgb = resizeRgbBicubic(image, width, height);
    const pixelBias = await w.vector("bias"), shift = [], scale = [];
    for (let i = 0; i < 3; i++) {
        shift.push(await w.vector(`offset${i}`));
        scale.push(await w.vector(`norm${i}`));
    }
    const normalize = (i, row) => layerNormWithBias(row, scale[i], shift[i]);
    const xs = [], ys = [];
    for (let i = 0; i < cols; i++) xs.push(await w.vector("position", i));
    for (let i = 0; i < rows; i++) ys.push(await w.vector("position", pos + i));
    const output = [];
    for (let first = 0; first < cols * rows; first += 16) {
        signal?.throwIfAborted();
        const patches = [];
        for (let i = first; i < Math.min(first + 16, cols * rows); i++) {
            const x = i % cols, y = Math.floor(i / cols);
            const pixels = new Float32Array(plane * 3);
            // llama.cpp GGUF columns are channel-first, unlike HF's original patch tensors.
            for (let py = 0; py < patch; py++) for (let px = 0; px < patch; px++) {
                const from = ((y * patch + py) * width + x * patch + px) * 3;
                for (let c = 0; c < 3; c++) pixels[c * plane + py * patch + px] = imageRgb[from + c] / 255;
            }
            patches.push(normalize(0, pixels));
        }
        const projected = await kernels.gemmaMatvec(w.tensor("pixels"), patches);
        const inputs = projected.map((row, i) => {
            const x = xs[(first + i) % cols], y = ys[Math.floor((first + i) / cols)];
            const norm = normalize(1, row.map((v, j) => v + pixelBias[j]));
            return rms(normalize(2, norm.map((v, j) => v + x[j] + y[j])), null, epsilon);
        });
        output.push(...await kernels.gemmaMatvec(w.tensor("vision"), inputs));
    }
    return output;
}

export async function encodeGemmaAudio(kernels, { shape, weights }, samples, signal) {
    if (!(samples instanceof Float32Array) || !samples.length || samples.length > 750 * shape.audio ||
        samples.some((x) => !Number.isFinite(x))) throw new Error("Gemma audio requires a finite clip of at most 30 seconds.");
    const out = [], frame = shape.audio;
    for (let first = 0; first < samples.length; first += 16 * frame) {
        signal?.throwIfAborted();
        const rows = [];
        for (let i = first; i < Math.min(first + 16 * frame, samples.length); i += frame) {
            const x = new Float32Array(frame);
            x.set(samples.subarray(i, i + frame));
            rows.push(rms(x, null, shape.epsilon));
        }
        out.push(...await kernels.gemmaMatvec(weights.tensor("audio"), rows));
    }
    return out;
}
