import { decodeHalf, encodeHalf } from "./numeric.js";

export const flashShape = Object.freeze({
    embedding: 4096, heads: 64, width: 512, groups: 8, qRank: 1024, outRank: 1024,
    hidden: 2048, experts: 256, selected: 6, layers: 43, vocab: 129280,
    indexHeads: 64, indexWidth: 128, indexTopK: 512, expertScale: 1.5,
});
export const proShape = Object.freeze({
    ...flashShape, variant: "pro", embedding: 7168, heads: 128, groups: 16, qRank: 1536,
    hidden: 3072, experts: 384, layers: 61, indexTopK: 1024, expertScale: 2.5,
});
export const windowRows = 128;
const rotary = 64;
const streams = 4;
const eps = Math.fround(1e-6);
const f32 = Math.fround;

export function flashLayerRatio(layer, shape = flashShape) {
    return layer < 2 ? (shape.variant === "pro" ? 128 : 0) : layer % 2 === 0 ? 4 : 128;
}

function createCompressorState() {
    return { compressed: [], pendingKV: [], pendingScores: [], priorKV: [], priorScores: [] };
}

export function createFlashLayerState() {
    return { position: 0, raw: [], ...createCompressorState(), index: createCompressorState() };
}

export function rms(x, weights, epsilon = eps) {
    let ss = 0;
    for (const v of x) ss += v * v;
    const scale = f32(1 / f32(Math.sqrt(f32(f32(ss / x.length) + epsilon))));
    return x.map((v, i) => f32(v * scale) * (weights ? weights[i] : 1));
}

export function sigmoid(z) {
    const e = f32(Math.exp(-Math.abs(z)));
    return z >= 0 ? f32(1 / f32(1 + e)) : f32(e / f32(1 + e));
}

function normalizeCombine(comb, stride, initial) {
    for (let i = 0; i < streams; i++) {
        const at = (j) => stride === 1 ? i * streams + j : i + j * streams;
        let largest = -Infinity;
        if (initial) {
            for (let j = 0; j < streams; j++) largest = Math.max(largest, comb[at(j)]);
        }
        let sum = 0;
        for (let j = 0; j < streams; j++) {
            const index = at(j);
            if (initial) comb[index] = Math.exp(f32(comb[index] - largest));
            sum = f32(sum + comb[index]);
        }
        const inv = f32(1 / (initial ? sum : f32(sum + eps)));
        for (let j = 0; j < streams; j++) {
            const index = at(j);
            comb[index] = f32(comb[index] * inv) + (initial ? eps : 0);
        }
    }
}

export function hcSplit(mix, scale, base) {
    const z = (i, scaleIndex) => f32(f32(mix[i] * scale[scaleIndex]) + base[i]);
    const pre = Float32Array.from({ length: streams }, (_, i) => sigmoid(z(i, 0)) + eps);
    const post = Float32Array.from({ length: streams }, (_, i) => 2 * sigmoid(z(i + streams, 1)));
    const comb = Float32Array.from({ length: streams * streams }, (_, i) => z(i + 2 * streams, 2));
    normalizeCombine(comb, 1, true);
    normalizeCombine(comb, streams, false);
    for (let i = 1; i < 20; i++) {
        normalizeCombine(comb, 1, false);
        normalizeCombine(comb, streams, false);
    }
    return { pre, post, comb };
}

async function hcPre(kernels, weights, kind, input, embedding, epsilon) {
    const names = [`hc_${kind}_scale`, `hc_${kind}_base`, `${kind}_norm`];
    const [scale, base, norm] = await Promise.all(names.map((name) => weights.vector(name)));
    const mix = await kernels.matvec(weights.tensor(`hc_${kind}_fn`), rms(input, undefined, epsilon));
    const split = hcSplit(mix, scale, base);
    return { normed: rms(mixStreams(input, split.pre, embedding), norm, epsilon), ...split };
}

export function mixStreams(input, pre, embedding) {
    const out = new Float32Array(embedding);
    for (let h = 0; h < pre.length; h++) {
        for (let d = 0; d < embedding; d++) out[d] += f32(input[h * embedding + d] * pre[h]);
    }
    return out;
}

export function embeddingStreams(embedding) {
    const x = new Float32Array(streams * embedding.length);
    for (let h = 0; h < streams; h++) x.set(embedding, h * embedding.length);
    return x;
}

export async function flashLogits(kernels, weights, input, shape) {
    const pre = await kernels.matvec(weights.tensor("output_hc_fn"), rms(input, undefined, shape.epsilon));
    const [scale, base, norm] = await Promise.all([
        weights.vector("output_hc_scale"), weights.vector("output_hc_base"), weights.vector("output_norm"),
    ]);
    const mix = pre.map((p, i) => sigmoid(f32(f32(p * scale[0]) + base[i])) + eps);
    return kernels.matvec(weights.tensor("output"), rms(mixStreams(input, mix, shape.embedding), norm, shape.epsilon));
}

export function hcPost(block, residual, { post, comb }) {
    const width = block.length;
    const out = new Float32Array(residual.length);
    for (let h = 0; h < streams; h++) {
        for (let d = 0; d < width; d++) {
            let acc = f32(block[d] * post[h]);
            for (let src = 0; src < streams; src++) {
                acc = f32(acc + f32(comb[h + src * streams] * residual[src * width + d]));
            }
            out[h * width + d] = acc;
        }
    }
    return out;
}

const ropeBase = 160_000;
const thetaStep = f32(Math.pow(ropeBase, -2 / rotary));
const rawThetaStep = f32(Math.pow(10_000, -2 / rotary));
const corr = (beta) => rotary * Math.log(65536 / (beta * 2 * Math.PI)) / (2 * Math.log(ropeBase));
const corrStart = Math.max(0, Math.floor(corr(32)));
const corrEnd = Math.min(rotary - 1, Math.ceil(corr(1)));

function rope(x, width, position, compressed, inverse = false) {
    let theta = f32(position);
    for (let pair = 0; pair < rotary / 2; pair++) {
        const ramp = f32(1 - Math.min(1, Math.max(0, (pair - corrStart) / Math.max(0.001, corrEnd - corrStart))));
        const angle = compressed ? f32(f32((theta / 16) * f32(1 - ramp)) + f32(theta * ramp)) : theta;
        const c = f32(Math.cos(angle));
        const s = f32(Math.sin(angle)) * (inverse ? -1 : 1);
        for (let off = width - rotary + pair * 2; off < x.length; off += width) {
            const a = x[off];
            const b = x[off + 1];
            x[off] = f32(a * c) - f32(b * s);
            x[off + 1] = f32(a * s) + f32(b * c);
        }
        theta = f32(theta * (compressed ? thetaStep : rawThetaStep));
    }
}

const fp8 = Float32Array.from({ length: 127 }, (_, code) => {
    const e = code >> 3;
    const m = code & 7;
    return e === 0 ? m / 512 : (1 + m / 8) * 2 ** (e - 7);
});

export function fp8Round(value) {
    const magnitude = Math.min(448, Math.abs(value));
    let lo = 0;
    let hi = fp8.length - 1;
    while (lo < hi) {
        const mid = (lo + hi + 1) >> 1;
        if (fp8[mid] <= magnitude) lo = mid;
        else hi = mid - 1;
    }
    if (lo < fp8.length - 1) {
        const below = magnitude - fp8[lo];
        const above = fp8[lo + 1] - magnitude;
        if (above < below || (above === below && (lo & 1))) lo++;
    }
    return value < 0 ? -fp8[lo] : fp8[lo];
}

function cacheRow(x, position, compressed) {
    rope(x, x.length, position, compressed);
    for (let off = 0; off < x.length - rotary; off += 64) {
        let peak = 0;
        for (let i = off; i < off + 64; i++) peak = Math.max(peak, Math.abs(x[i]));
        const scale = 2 ** Math.ceil(f32(Math.log2(f32(Math.max(peak, 1e-4) / 448))));
        for (let i = off; i < off + 64; i++) x[i] = fp8Round(x[i] / scale) * scale;
    }
    return halfRound(x);
}

function halfRound(x) {
    return x.map((v) => decodeHalf(encodeHalf(v)));
}

const fp4 = [0, 0.5, 1, 1.5, 2, 3, 4, 6];

// The indexer simulates E2M1 activations after an orthonormal 128-wide Hadamard.
export function indexerQat(x) {
    for (let h = 0; h < x.length; h += 128) {
        for (let stride = 1; stride < 128; stride *= 2) {
            for (let off = h; off < h + 128; off += 2 * stride) {
                for (let j = off; j < off + stride; j++) {
                    const a = x[j], b = x[j + stride];
                    x[j] = a + b;
                    x[j + stride] = a - b;
                }
            }
        }
        for (let i = h; i < h + 128; i++) x[i] *= f32(1 / Math.sqrt(128));
        for (let off = h; off < h + 128; off += 32) {
            let peak = f32(7.052966104933725e-38);
            for (let i = off; i < off + 32; i++) peak = Math.max(peak, Math.abs(x[i]));
            const scale = 2 ** Math.ceil(f32(Math.log2(f32(peak / 6))));
            for (let i = off; i < off + 32; i++) {
                const target = Math.min(6, Math.abs(x[i]) / scale);
                let nearest = 0;
                for (let code = 1; code < fp4.length; code++) {
                    const diff = Math.abs(target - fp4[code]);
                    const best = Math.abs(target - fp4[nearest]);
                    if (diff < best || (diff === best && !(code & 1) && (nearest & 1))) nearest = code;
                }
                x[i] = (x[i] < 0 ? -1 : 1) * fp4[nearest] * scale;
            }
        }
    }
}

function pool(kvs, scores, width, priorKV, priorScores) {
    const overlapping = priorKV !== undefined;
    const currentBase = overlapping ? width : 0;
    return Float32Array.from({ length: width }, (_, i) => {
        let peak = -Infinity;
        for (const row of scores) peak = Math.max(peak, row[currentBase + i]);
        if (overlapping) for (const row of priorScores) peak = Math.max(peak, row[i]);
        let sum = 0;
        let mass = 0;
        for (let r = 0; r < scores.length; r++) {
            const weight = f32(Math.exp(f32(scores[r][currentBase + i] - peak)));
            const older = overlapping && priorKV.length ? f32(Math.exp(f32(priorScores[r][i] - peak))) : 0;
            mass = f32(mass + f32(older + weight));
            if (older) sum = f32(sum + f32(older * priorKV[r][i]));
            sum = f32(sum + f32(weight * kvs[r][currentBase + i]));
        }
        return sum / mass;
    });
}

async function stageCompression(weights, project, state, input, width, name, ratio, pos, indexer, epsilon) {
    const slot = pos % ratio;
    const kv = await project(`${name}_kv`, input);
    const score = await project(`${name}_gate`, input);
    const ape = await weights.vector(`${name}_ape`, slot);
    for (let i = 0; i < score.length; i++) score[i] += ape[i];
    let row;
    if (slot === ratio - 1) {
        const previous = ratio === 4 ? [state.priorKV, state.priorScores] : [];
        const pooled = pool([...state.pendingKV, kv], [...state.pendingScores, score], width, ...previous);
        const normed = rms(pooled, await weights.vector(`${name}_norm`), epsilon);
        if (indexer) {
            rope(normed, width, pos - slot, true);
            indexerQat(normed);
            row = halfRound(normed);
        } else {
            row = cacheRow(normed, pos - slot, true);
        }
    }
    return { kv, score, row };
}

function commitCompression(state, staged, overlap) {
    state.pendingKV.push(staged.kv);
    state.pendingScores.push(staged.score);
    if (!staged.row) return;
    state.compressed.push(staged.row);
    if (overlap) {
        state.priorKV = state.pendingKV;
        state.priorScores = state.pendingScores;
    }
    state.pendingKV = [];
    state.pendingScores = [];
}

async function selectCompressed(kernels, project, keys, qRank, norm, shape, position) {
    const { indexWidth, indexHeads, indexTopK } = shape;
    if (keys.length <= indexTopK) return null;
    const q = await project("indexer.attn_q_b", qRank);
    rope(q, indexWidth, position, true);
    indexerQat(q);
    const weights = await project("indexer.proj", norm);
    const scale = f32(1 / f32(Math.sqrt(indexWidth * indexHeads)));
    for (let h = 0; h < weights.length; h++) weights[h] *= scale;
    const scores = await kernels.indexScores(q, keys, weights, indexWidth);
    const top = Array.from(scores.keys()).sort((a, b) => scores[b] - scores[a] || a - b).slice(0, indexTopK);
    return new Set(top);
}

export function swiglu(gate, up, weight = 1, limit = 10) {
    return gate.map((raw, i) => {
        const g = limit ? Math.min(limit, raw) : raw;
        const u = limit ? Math.max(-limit, Math.min(limit, up[i])) : up[i];
        return f32(f32(g * sigmoid(g)) * u) * weight;
    });
}

export function route(logits, bias, count, expertScale, hashed) {
    const probs = logits.map((x) => Math.sqrt(x > 20 ? x : x < -20 ? f32(Math.exp(x)) :
        f32(Math.log1p(f32(Math.exp(x))))));
    return routeProbabilities(probs, bias, count, expertScale, hashed);
}

export function routeProbabilities(probs, bias, count, expertScale, hashed) {
    const selection = bias ? probs.map((value, i) => value + bias[i]) : probs;
    const ids = hashed ? Array.from(hashed) :
        Array.from(probs.keys()).sort((a, b) => selection[b] - selection[a] || a - b).slice(0, count);
    if (ids.length !== count || ids.some((id) => !Number.isInteger(id) || id < 0 || id >= probs.length)) {
        throw new Error("Hash routing selected an invalid expert.");
    }
    const mass = Math.max(2 ** -14, ids.reduce((sum, id) => f32(sum + probs[id]), 0));
    return ids.map((id) => ({ id, weight: f32(f32(probs[id] / mass) * expertScale) }));
}

function checkLayerState(state, ratio) {
    const { position, raw, compressed, pendingKV, pendingScores } = state;
    const slot = ratio ? position % ratio : 0;
    const count = ratio ? Math.floor(position / ratio) : 0;
    if (!Number.isSafeInteger(position) || position < 0 || raw.length !== Math.min(position, windowRows) ||
        compressed.length !== count || pendingKV.length !== slot || pendingScores.length !== slot ||
        (ratio === 4 && (state.index.compressed.length !== count || state.index.pendingKV.length !== slot ||
                         state.index.pendingScores.length !== slot))) {
        throw new Error("Inconsistent Flash layer position or cache state.");
    }
}

async function stageAttention(kernels, weights, project, input, dims, position, ratio) {
    const { embedding, heads, width, epsilon } = dims;
    if (!(input instanceof Float32Array) || input.length !== streams * embedding ||
        input.some((v) => !Number.isFinite(v))) {
        throw new Error("Expected four finite residual streams for the HCA layer.");
    }
    const attn = await hcPre(kernels, weights, "attn", input, embedding, epsilon);
    const qLow = await project("attn_q_a", attn.normed);
    const qRanked = rms(qLow, await weights.vector("attn_q_a_norm"), epsilon);
    const q = await project("attn_q_b", qRanked);
    for (let h = 0; h < heads; h++) q.set(rms(q.subarray(h * width, (h + 1) * width), undefined, epsilon), h * width);
    rope(q, width, position, ratio !== 0);

    const kv = await project("attn_kv", attn.normed);
    const rawRow = cacheRow(rms(kv, await weights.vector("attn_kv_a_norm"), epsilon), position, ratio !== 0);
    return { attn, q, qRanked, rawRow };
}

async function finishFlashRow(kernels, weights, project, state, input, dims, layer, token, staged, visualRows, visualBias) {
    const { embedding, heads, width, groups, outRank, hidden, selected, expertScale = 1.5, epsilon } = dims;
    const { position, raw, compressed } = state;
    const ratio = flashLayerRatio(layer, dims);
    const { attn, q, qRanked, rawRow } = staged;
    const hca = ratio ? await stageCompression(weights, project, state, attn.normed, width,
        "attn_compressor", ratio, position, false, epsilon) : null;
    let index, allowed;
    if (ratio === 4) {
        index = await stageCompression(weights, project, state.index, attn.normed, dims.indexWidth,
            "indexer_compressor", ratio, position, true, epsilon);
        const keys = index.row ? [...state.index.compressed, index.row] : state.index.compressed;
        allowed = await selectCompressed(kernels, project, keys, qRanked, attn.normed, dims, position);
    }
    const rows = hca?.row ? [...compressed, hca.row] : compressed;
    const rawStart = raw.length === windowRows ? 1 : 0;
    const visible = visualRows ?? [...raw.slice(rawStart), rawRow];
    const history = new Float32Array((visible.length + (allowed?.size ?? rows.length)) * width);
    let row = 0;
    for (const rawRow of visible) history.set(rawRow, row++ * width);
    for (let i = 0; i < rows.length; i++) {
        if (!allowed || allowed.has(i)) history.set(rows[i], row++ * width);
    }
    const attended = await kernels.attention(q, history, await weights.vector("attn_sinks"), width);
    rope(attended, width, position, ratio !== 0, true);

    const grouped = new Float32Array(groups * outRank);
    const groupWidth = heads / groups * width;
    for (let g = 0; g < groups; g++) {
        const block = attended.subarray(g * groupWidth, (g + 1) * groupWidth);
        grouped.set(await project("attn_output_a", block, g * outRank, outRank), g * outRank);
    }
    const attnOut = await project("attn_output_b", grouped);
    const afterAttn = hcPost(attnOut, input, attn);

    const ffn = await hcPre(kernels, weights, "ffn", afterAttn, embedding, epsilon);
    const logits = await project("ffn_gate_inp", ffn.normed);
    const experts = visualBias ? route(logits, visualBias, selected, expertScale) : layer < 3
        ? route(logits, null, selected, expertScale, await weights.vector("ffn_gate_tid2eid", token))
        : route(logits, await weights.vector("exp_probs_b"), selected, expertScale);
    const routed = new Float32Array(embedding);
    for (const { id, weight } of experts) {
        const gate = await project("ffn_gate_exps", ffn.normed, id * hidden, hidden);
        const up = await project("ffn_up_exps", ffn.normed, id * hidden, hidden);
        const down = await project("ffn_down_exps", swiglu(gate, up, weight), id * embedding, embedding);
        for (let i = 0; i < embedding; i++) routed[i] += down[i];
    }
    const gate = await project("ffn_gate_shexp", ffn.normed);
    const up = await project("ffn_up_shexp", ffn.normed);
    const shared = await project("ffn_down_shexp", swiglu(gate, up));
    const out = hcPost(routed.map((v, i) => v + shared[i]), afterAttn, ffn);
    if (out.length !== input.length || out.some((v) => !Number.isFinite(v))) {
        throw new Error("Invalid decoder layer output; cache was not advanced.");
    }

    if (rawStart) raw.shift();
    raw.push(rawRow);
    if (hca) commitCompression(state, hca, ratio === 4);
    if (index) commitCompression(state.index, index, true);
    state.position++;
    return { output: out, selected: experts };
}

// Each state belongs to one layer and only advances after successful evaluation.
export async function decodeFlashBlock(kernels, weights, state, input, dims, layer, token) {
    const ratio = flashLayerRatio(layer, dims);
    checkLayerState(state, ratio);
    const project = (name, v, start, count) => kernels.matvec(weights.tensor(name), v, start, count);
    const staged = await stageAttention(kernels, weights, project, input, dims, state.position, ratio);
    return finishFlashRow(kernels, weights, project, state, input, dims, layer, token, staged);
}

export function flashImageRawBounds(position, imageStart, imageEnd) {
    const windowStart = Math.max(0, position + 1 - windowRows);
    return position >= imageStart && position < imageEnd
        ? [Math.min(windowStart, imageStart), imageEnd - 1] : [windowStart, position];
}

export async function decodeFlashImageBlock(kernels, weights, state, inputs, dims, layer, imageStart, visualBias, signal) {
    const ratio = flashLayerRatio(layer, dims), start = state.position, end = start + inputs.length;
    checkLayerState(state, ratio);
    if (dims.variant !== "vision-exp" || imageStart < start || imageStart >= end || inputs.length > 384 ||
        !(visualBias instanceof Float32Array) || visualBias.length !== dims.experts) {
        throw new Error("Invalid Flash Vision Experimental prefill or visual router bias.");
    }
    const project = (name, v, first, count) => kernels.matvec(weights.tensor(name), v, first, count);
    const staged = [];
    // Raw image attention sees the whole image, but compressed and indexer rows stay causal.
    for (const [offset, input] of inputs.entries()) {
        signal?.throwIfAborted();
        staged.push(await stageAttention(kernels, weights, project, input, dims, start + offset, ratio));
    }
    const base = start - state.raw.length;
    const visible = [...state.raw, ...staged.map(({ rawRow }) => rawRow)];
    const copy = (cache) => ({
        ...cache, compressed: cache.compressed.slice(), pendingKV: cache.pendingKV.slice(), pendingScores: cache.pendingScores.slice(),
    });
    const working = { ...copy(state), raw: state.raw.slice(), index: copy(state.index) };
    const output = [];
    for (const [offset, input] of inputs.entries()) {
        signal?.throwIfAborted();
        const [lo, hi] = flashImageRawBounds(start + offset, imageStart, end);
        output.push(await finishFlashRow(kernels, weights, project, working, input, dims, layer, null,
            staged[offset], visible.slice(Math.max(0, lo - base), hi + 1 - base), visualBias));
    }
    signal?.throwIfAborted();
    Object.assign(state, working);
    return output;
}

export function decodeFlashHca(kernels, weights, state, input, dims = flashShape) {
    return decodeFlashBlock(kernels, weights, state, input, dims, 3);
}
