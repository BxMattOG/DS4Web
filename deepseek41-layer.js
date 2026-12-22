import { embeddingStreams, flashShape, fp8Round, hcPost, hcSplit, mixStreams, rms, route, sigmoid,
    swiglu, windowRows } from "./flash-layer.js";
import { createEngramLookup, readEngramRows } from "./deepseek41-engram.js";
import { bf16 } from "./numeric.js";

export const deepSeek41Shape = Object.freeze({
    ...flashShape, variant: "v41", embedding: 5120, qRank: 1280, hidden: 2304, experts: 384,
    layers: 40, indexHeads: 32, maxContext: 1048576, ratioOneStart: 20,
    kvSources: [2, 8, 14, 20], indexSources: [2, 8, 14, 20, 24, 28, 32, 36],
    engramLayers: [1, 14], engramRows: [384006168, 384016682], candidateBlocks: 2048,
});
const f32 = Math.fround;
const epsilon = f32(1e-20);
const rotary = 64;
const candidateWidth = 8;
const mxfp4 = [0, 0.5, 1, 1.5, 2, 3, 4, 6];
const fp4Floor = f32(7.052966104933725e-38);

export function v41Ratio(layer, shape = deepSeek41Shape) {
    return layer < 2 ? 0 : layer < shape.ratioOneStart ? 2 : 1;
}

const frequencies = [10000, 160000].map((base, compressed) => {
    const corr = (beta) => rotary * Math.log(65536 / (beta * 2 * Math.PI)) / (2 * Math.log(base));
    const lo = Math.floor(corr(32)), hi = Math.ceil(corr(1));
    return Float32Array.from({ length: rotary / 2 }, (_, i) => {
        const f = f32(1 / f32(base ** (i / 32)));
        if (!compressed) return f;
        const ramp = f32(Math.min(1, Math.max(0, (i - lo) / (hi - lo))));
        const smooth = f32(1 - ramp);
        return f32(f32((f / 16) * f32(1 - smooth)) + f32(f * smooth));
    });
});

export function v41Rope(x, width, position, compressed, inverse = false) {
    const table = frequencies[Number(Boolean(compressed))];
    for (let j = 0; j < table.length; j++) {
        const theta = f32(position * table[j]);
        const c = f32(Math.cos(theta)), s = f32(Math.sin(theta)) * (inverse ? -1 : 1);
        for (let off = width - rotary + 2 * j; off < x.length; off += width) {
            const a = x[off], b = x[off + 1];
            x[off] = bf16(f32(a * c) - f32(b * s));
            x[off + 1] = bf16(f32(a * s) + f32(b * c));
        }
    }
    return x;
}

function fp4Round(value) {
    let best = 0;
    for (let i = 1; i < mxfp4.length; i++) {
        const diff = Math.abs(value - mxfp4[i]), previous = Math.abs(value - mxfp4[best]);
        if (diff < previous || (diff === previous && (best & 1))) best = i;
    }
    return mxfp4[best];
}

// Unlike V4's tail-preserving KV and Hadamard indexer, V4.1 quantizes whole
// roped rows. The latent cache uses 16-wide E4M3 scales; raw/index rows use E8M0.
export function v41Quantize(x, mode) {
    const block = mode === "latent" ? 16 : 32;
    if (!x.length || x.length % block || x.some((value) => !Number.isFinite(value))) {
        throw new Error(`Invalid V4.1 ${mode} quantization input.`);
    }
    const raw = mode === "raw";
    for (let off = 0; off < x.length; off += block) {
        let peak = 0;
        for (let i = off; i < off + block; i++) {
            x[i] = bf16(x[i]);
            peak = Math.max(peak, Math.abs(x[i]));
        }
        const scale = mode === "latent"
            ? fp8Round(f32(Math.max(peak, 0.01171875) / 6))
            : 2 ** Math.ceil(Math.log2(f32(raw ? Math.max(peak, f32(1e-4)) * f32(1 / 448)
                : Math.max(peak, fp4Floor) * f32(1 / 6))));
        for (let i = off; i < off + block; i++) {
            const magnitude = f32(Math.abs(x[i]) / scale);
            const rounded = raw ? fp8Round(magnitude) : fp4Round(magnitude);
            x[i] = bf16((x[i] < 0 ? -rounded : rounded) * scale);
        }
    }
    return x;
}

export function v41PoolPair(previous, scores, row, rowScores) {
    return row.map((value, i) => {
        const peak = Math.max(scores[i], rowScores[i]);
        const a = f32(Math.exp(f32(scores[i] - peak))), b = f32(Math.exp(f32(rowScores[i] - peak)));
        return bf16(f32(f32(previous[i] * a) + f32(value * b)) / f32(a + b));
    });
}

export function v41EngramGate(residual, kv, qNorm, kNorm, width) {
    const output = new Float32Array(residual.length);
    for (let head = 0; head < 4; head++) {
        const start = head * width;
        let h2 = 0, k2 = 0, dot = 0;
        for (let j = start; j < start + width; j++) {
            const h = residual[j], k = kv[j];
            h2 += h * h;
            k2 += k * k;
            dot += f32(f32(h * f32(qNorm[j] * kNorm[j])) * k);
        }
        const normalized = f32(dot / Math.sqrt((h2 / width + epsilon) * (k2 / width + epsilon) * width));
        const sign = normalized < 0 || Object.is(normalized, -0) ? -1 : 1;
        const gate = sigmoid(sign * f32(Math.sqrt(Math.max(Math.abs(normalized), 1e-6))));
        for (let i = 0; i < width; i++) output[start + i] = bf16(residual[start + i] + gate * kv[4 * width + i]);
    }
    return output;
}

function bestIds(scores, count) {
    return Array.from(scores.keys()).sort((a, b) => scores[b] - scores[a] || a - b).slice(0, count);
}

export function v41CandidateBlocks(scores, count) {
    const blocks = new Float32Array(Math.ceil(scores.length / candidateWidth)).fill(-Infinity);
    for (let i = 0; i < scores.length; i++) {
        const block = Math.floor(i / candidateWidth);
        blocks[block] = Math.max(blocks[block], scores[i]);
    }
    if (blocks.length > 0) blocks[blocks.length - 1] = Infinity;
    return bestIds(blocks, count).sort((a, b) => a - b);
}

function requireFinite(values, what) {
    if (values.some((value) => !Number.isFinite(value))) throw new Error(`Nonfinite V4.1 ${what}.`);
    return values;
}

export function createDeepSeek41Decoder(kernels, model) {
    const { shape, head } = model;
    const { width, heads, embedding, indexWidth, indexHeads, groups, outRank, hidden, selected, expertScale } = shape;
    const raw = model.layers.map(() => []);
    const owners = shape.kvSources.map(() => ({ keys: [], latent: [], even: null, scores: null }));
    const hash = createEngramLookup(model.engram);
    async function project(weights, name, input, round, start, count) {
        const values = await kernels.matvec(weights.tensor(name), input, start, count, { floatQ8: true });
        return round ? values.map(bf16) : values;
    }
    const norm = (x, weights) => rms(x, weights, epsilon).map(bf16);
    const collapse = (x, pre) => mixStreams(x, pre, embedding).map(bf16);

    async function blockInput(weights, kind, input, previous) {
        const [scale, base, learned] = await Promise.all(
            [`hc_${kind}_scale`, `hc_${kind}_base`, `${kind}_norm`].map((name) => weights.vector(name)));
        const mix = await project(weights, `hc_${kind}_fn`, rms(input, undefined, epsilon), false);
        return { split: hcSplit(mix, scale, base), x: norm(collapse(input, previous), learned) };
    }

    async function publish(weights, x, index, ratio, pos, owner) {
        let latent = await project(weights, "attn_compressor_kv", x, ratio === 1);
        if (ratio === 2) {
            const scores = await project(weights, "attn_compressor_gate", x, false);
            if (pos % 2 === 0) {
                owner.even = latent;
                owner.scores = scores;
                return;
            }
            if (!owner.even) throw new Error(`V4.1 block ${index} is missing the previous compression row.`);
            latent = v41PoolPair(owner.even, owner.scores, latent, scores);
            owner.even = owner.scores = null;
        }
        latent = norm(latent, await weights.vector("attn_compressor_norm"));
        const key = norm(await project(weights, "indexer.attn_k", latent, true),
            await weights.vector("indexer.k_norm"));
        const start = pos + 1 - ratio;
        owner.keys.push(requireFinite(v41Quantize(v41Rope(key, indexWidth, start, true), "index"), "index cache row"));
        owner.latent.push(requireFinite(v41Quantize(v41Rope(latent, width, start, true), "latent"), "compressed KV row"));
    }

    async function select(owner, weights, x, qr, index, pos, token) {
        const allKeys = owner.keys;
        const count = Math.min(shape.indexTopK, allKeys.length);
        if (count === 0) return [];
        if (!shape.indexSources.includes(index)) {
            if (token.chosen.length !== count) throw new Error(`V4.1 block ${index} is missing its index selection.`);
            return token.chosen;
        }
        const candidateSource = shape.ratioOneStart;
        const useCandidates = index > candidateSource && token.candidates;
        if (!useCandidates && allKeys.length === count) return Array.from(allKeys.keys());
        let ids;
        if (useCandidates) {
            ids = [];
            for (const block of token.candidates) {
                for (let i = block * candidateWidth; i < Math.min(allKeys.length, (block + 1) * candidateWidth); i++) {
                    ids.push(i);
                }
            }
        }
        const q = v41Quantize(v41Rope(await project(weights, "indexer.attn_q_b", qr, true), indexWidth, pos, true), "index");
        const scale = f32(1 / Math.sqrt(indexHeads * indexWidth));
        const iw = (await project(weights, "indexer.proj", x, true)).map((v) => v * scale);
        const scores = await kernels.indexScores(q, ids ? ids.map((i) => allKeys[i]) : allKeys, iw, indexWidth);
        if (index === candidateSource && Math.ceil(scores.length / candidateWidth) > shape.candidateBlocks) {
            token.candidates = v41CandidateBlocks(scores, shape.candidateBlocks);
        }
        return bestIds(scores, count).map((i) => ids ? ids[i] : i);
    }

    return {
        async begin(id, imageRow) {
            const input = imageRow ?? await head.vector("token_embd", id);
            return { residual: embeddingStreams(input), pre: Float32Array.of(1, 0, 0, 0), rows: hash(id, imageRow != null),
                chosen: [], candidates: null };
        },
        async block(weights, token, index, pos) {
            let residual = token.residual;
            const e = shape.engramLayers.indexOf(index);
            if (e >= 0 && token.rows) {
                const rows = await readEngramRows(weights.tensor("engram_embd"), token.rows[e]);
                const values = await project(weights, "engram_kv", rows, true);
                async function normRows(name) {
                    const rows = await Promise.all(Array.from({ length: 4 }, (_, i) => weights.vector(name, i)));
                    const all = new Float32Array(4 * embedding);
                    for (const [i, row] of rows.entries()) all.set(row, i * embedding);
                    return all;
                }
                const [qw, kw] = await Promise.all([normRows("engram_q_norm"), normRows("engram_k_norm")]);
                residual = v41EngramGate(residual, values, qw, kw, embedding);
            }
            const { split: attn, x } = await blockInput(weights, "attn", residual, token.pre);
            const qr = norm(await project(weights, "attn_q_a", x, true), await weights.vector("attn_q_a_norm"));
            const q = await project(weights, "attn_q_b", qr, true);
            const kv = norm(await project(weights, "attn_kv", x, true), await weights.vector("attn_kv_a_norm"));
            const ratio = v41Ratio(index, shape);
            v41Rope(q, width, pos, ratio);
            const ownRaw = raw[index];
            if (ownRaw.length !== Math.min(pos, windowRows)) throw new Error(`V4.1 block ${index} cache position disagrees.`);
            if (ownRaw.length === windowRows) ownRaw.shift();
            ownRaw.push(requireFinite(v41Quantize(v41Rope(kv, width, pos, ratio), "raw"), "raw KV row"));
            let compressed = [];
            if (ratio) {
                const ownerIndex = shape.kvSources.findLastIndex((source) => source <= index);
                const owner = owners[ownerIndex];
                if (shape.kvSources[ownerIndex] === index) await publish(weights, x, index, ratio, pos, owner);
                const expectedRows = Math.floor((pos + 1) / ratio);
                if (owner.keys.length !== expectedRows || owner.latent.length !== expectedRows) {
                    throw new Error(`V4.1 block ${index} shared cache has the wrong number of rows at position ${pos}.`);
                }
                token.chosen = await select(owner, weights, x, qr, index, pos, token);
                compressed = token.chosen.map((index) => owner.latent[index]);
            }
            const history = new Float32Array((ownRaw.length + compressed.length) * width);
            for (const [i, row] of [...ownRaw, ...compressed].entries()) history.set(row, i * width);
            const attended = (await kernels.attention(q, history, await weights.vector("attn_sinks"), width)).map(bf16);
            v41Rope(attended, width, pos, ratio, true);
            const grouped = new Float32Array(groups * outRank);
            const groupWidth = heads / groups * width;
            for (let g = 0; g < groups; g++) {
                const slice = attended.subarray(g * groupWidth, (g + 1) * groupWidth);
                grouped.set(await project(weights, "attn_output_a", slice, true, g * outRank, outRank), g * outRank);
            }
            const after = hcPost(await project(weights, "attn_output_b", grouped, true), residual, attn).map(bf16);
            const { split: ffn, x: normed } = await blockInput(weights, "ffn", after, attn.pre);
            const logits = await project(weights, "ffn_gate_inp", normed, false);
            const experts = route(logits, await weights.vector(token.rows ? "exp_probs_b" : "exp_probs_b_vl"), selected, expertScale);
            const routed = new Float32Array(embedding);
            for (const { id, weight } of experts) {
                const gate = await project(weights, "ffn_gate_exps", normed, false, id * hidden, hidden);
                const up = await project(weights, "ffn_up_exps", normed, false, id * hidden, hidden);
                const down = await project(weights, "ffn_down_exps", swiglu(gate, up, weight), false, id * embedding, embedding);
                for (let i = 0; i < embedding; i++) routed[i] += down[i];
            }
            const gate = await project(weights, "ffn_gate_shexp", normed, true);
            const up = await project(weights, "ffn_up_shexp", normed, true);
            const shared = await project(weights, "ffn_down_shexp", swiglu(gate, up).map(bf16), true);
            const ffnOut = routed.map((value, i) => bf16(value + shared[i]));
            token.residual = requireFinite(hcPost(ffnOut, after, ffn).map(bf16), `block ${index} output`);
            token.pre = ffn.pre;
        },
        async logits(token) {
            return project(head, "output", norm(collapse(token.residual, token.pre), await head.vector("output_norm")), false);
        },
    };
}
