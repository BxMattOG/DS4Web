import { embeddingStreams, hcPost, hcSplit, mixStreams, rms, routeProbabilities, sigmoid, swiglu } from "./flash-layer.js";
import { glmHasIndexer, isKda } from "./glm-weights.js";
import { decodeHalf, encodeHalf } from "./numeric.js";

const epsilon = Math.fround(1e-5);
const f32 = Math.fround;
const half = (x) => decodeHalf(encodeHalf(x));

export function glmRope(x, width, offset, count, pos) {
    for (let i = 0; i < count; i += 2) {
        const theta = f32(pos * f32(8000000 ** (-i / count)));
        const c = f32(Math.cos(theta)), s = f32(Math.sin(theta));
        for (let j = offset + i; j < x.length; j += width) {
            const a = x[j], b = x[j + 1];
            x[j] = f32(a * c) - f32(b * s);
            x[j + 1] = f32(a * s) + f32(b * c);
        }
    }
}

export function glmIndexNorm(x, weight, bias) {
    const mean = x.reduce((sum, v) => sum + v, 0) / x.length;
    const variance = x.reduce((sum, v) => sum + (v - mean) ** 2, 0) / x.length;
    const inv = 1 / Math.sqrt(variance + 1e-6);
    return x.map((v, i) => (v - mean) * inv * weight[i] + bias[i]);
}

export function glmPool(rows, gates) {
    return rows[0].map((_, column) => {
        const peak = Math.max(...gates.map((g) => g[column]));
        let sum = 0, mass = 0;
        for (let j = 0; j < rows.length; j++) {
            const weight = Math.exp(gates[j][column] - peak);
            sum += weight * rows[j][column];
            mass += weight;
        }
        return half(sum / mass);
    });
}

export function glmSelectedPositions(scores, visible, topK, pool = 1) {
    if (visible <= topK) return Array.from({ length: visible }, (_, i) => i);
    const selected = Array.from(scores.keys()).sort((a, b) => scores[b] - scores[a] || a - b)
        .slice(0, topK / pool);
    const ids = selected.flatMap((id) => Array.from({ length: pool }, (_, i) => id * pool + i));
    for (let i = visible - visible % pool; i < visible; i++) ids.push(i);
    return ids;
}

export function createGlmDecoder(kernels, model) {
    const { shape, head } = model;
    const { embedding, heads, keyWidth, valueWidth, rotary, kvRank, indexWidth, indexHeads, indexTopK,
        selected, denseLayers, hidden } = shape;
    const flash = shape.arch === "glm5-next";
    const pool = flash ? shape.pool : 1;
    const norm = (x, weight) => rms(x, weight, epsilon);
    const state = model.layers.map(() => ({ kv: [], index: [], pending: [], gates: [], kda: null }));
    const project = (w, name, input, start, count) => kernels.matvec(w.tensor(name), input, start, count, { floatQ8: true });

    async function blockInput(w, kind, input) {
        const learned = await w.vector(`${kind}_norm`);
        if (!flash) return { x: norm(input, learned) };
        const mix = await project(w, `hc_${kind}_fn`, norm(input));
        const [scale, base] = await Promise.all([w.vector(`hc_${kind}_scale`), w.vector(`hc_${kind}_base`)]);
        const split = hcSplit(mix, scale, base);
        return { x: norm(mixStreams(input, split.pre, embedding), learned), split };
    }

    async function indexRows(w, cache, token, x, qr, pos) {
        const input = flash ? x : token.residual;
        const key = await project(w, "indexer.attn_k", input);
        const [scale, bias] = await Promise.all([w.vector("indexer.k_norm"), w.vector("indexer.k_norm_b")]);
        const normalized = glmIndexNorm(key, scale, bias);
        if (!flash) {
            glmRope(normalized, indexWidth, 0, rotary, pos);
            cache.index.push(normalized.map(half));
        } else {
            const offset = pos % pool;
            const gate = await project(w, "indexer.pool_gate", x);
            const ape = await w.vector("indexer.pool_ape", offset);
            cache.pending.push(normalized);
            cache.gates.push(gate.map((v, i) => v + ape[i]));
            if (offset + 1 === pool) {
                cache.index.push(glmPool(cache.pending, cache.gates));
                cache.pending.length = cache.gates.length = 0;
            }
        }
        let scores = [];
        if (pos + 1 > indexTopK) {
            const query = await project(w, "indexer.attn_q_b", qr);
            if (rotary) glmRope(query, indexWidth, 0, rotary, pos);
            const factor = 1 / Math.sqrt(indexHeads * indexWidth);
            const weight = (await project(w, "indexer.proj", input)).map((v) => v * factor);
            scores = await kernels.indexScores(query, cache.index, weight, indexWidth);
        }
        return glmSelectedPositions(scores, pos + 1, indexTopK, pool);
    }

    async function dsa(w, cache, token, layer, pos, x) {
        const qr = norm(await project(w, "attn_q_a", x), await w.vector("attn_q_a_norm"));
        const query = await project(w, "attn_q_b", qr);
        const unrotated = keyWidth - rotary;
        if (rotary) glmRope(query, keyWidth, unrotated, rotary, pos);
        const kv = await project(w, "attn_kv_a_mqa", x);
        const width = kvRank + rotary;
        const row = new Float32Array(width);
        row.set(norm(kv.subarray(0, kvRank), await w.vector("attn_kv_a_norm")));
        row.set(kv.subarray(kvRank), kvRank);
        cache.kv.push(row.map(half));
        if (glmHasIndexer(shape, layer)) token.indices = await indexRows(w, cache, token, x, qr, pos);
        if (!token.indices?.length) throw new Error("GLM attention is missing its selected indices.");
        const keys = new Float32Array(width * token.indices.length);
        for (const [i, id] of token.indices.entries()) {
            if (!cache.kv[id]) throw new Error(`GLM block ${layer} selected invisible KV row ${id} at token ${pos}.`);
            const key = keys.subarray(i * width, (i + 1) * width);
            key.set(cache.kv[id]);
            if (rotary) glmRope(key, width, kvRank, rotary, id);
        }

        // Absorb K_B into Q, keeping only one latent KV row per token/layer.
        const queryLow = new Float32Array(heads * width);
        for (let h = 0; h < heads; h++) {
            const offset = h * keyWidth;
            queryLow.set(await project(w, "attn_k_b", query.subarray(offset, offset + unrotated), h * kvRank, kvRank), h * width);
            queryLow.set(query.subarray(offset + unrotated, offset + keyWidth), h * width + kvRank);
        }
        const attended = await kernels.attention(queryLow, keys, null, width, keyWidth);
        const values = new Float32Array(heads * valueWidth);
        for (let h = 0; h < heads; h++) {
            values.set(await project(w, "attn_v_b", attended.subarray(h * width, h * width + kvRank),
                h * valueWidth, valueWidth), h * valueWidth);
        }
        return project(w, "attn_output", values);
    }

    async function kda(w, cache, x) {
        if (!cache.kda) {
            const { kdaHeads, kdaWidth } = shape;
            const projection = kdaHeads * kdaWidth;
            const weights = new Float32Array(13 * projection + kdaHeads + kdaWidth);
            const conv = await Promise.all(["q", "k", "v"].map((s) => w.plainTable(`kda_${s}_conv`)));
            for (const [i, data] of conv.entries()) weights.set(data, i * 4 * projection);
            weights.set(await w.vector("kda_a_log"), 12 * projection);
            weights.set(await w.vector("kda_dt_bias"), 12 * projection + kdaHeads);
            weights.set(await w.vector("kda_o_norm"), 13 * projection + kdaHeads);
            cache.kda = { run: kernels.createKdaState(kdaHeads, kdaWidth, epsilon), weights };
        }
        const q = await project(w, "kda_q", x), k = await project(w, "kda_k", x), v = await project(w, "kda_v", x);
        const f = await project(w, "kda_f_b", await project(w, "kda_f_a", x));
        const g = await project(w, "kda_g_b", await project(w, "kda_g_a", x));
        const beta = await project(w, "kda_beta", x);
        return project(w, "kda_output", await cache.kda.run([q, k, v, f, g, beta], cache.kda.weights));
    }

    function add(a, b) {
        const out = a.map((x, i) => x + b[i]);
        if (out.some((x) => !Number.isFinite(x))) throw new Error("Nonfinite GLM residual.");
        return out;
    }

    async function ffn(w, x, layer) {
        const limit = flash ? 10 : 0;
        const shared = layer >= denseLayers;
        const suffix = shared ? "_shexp" : "";
        const gate = await project(w, `ffn_gate${suffix}`, x);
        const up = await project(w, `ffn_up${suffix}`, x);
        const out = await project(w, `ffn_down${suffix}`, swiglu(gate, up, 1, limit));
        if (!shared) return out;
        const probs = (await project(w, "ffn_gate_inp", x)).map(sigmoid);
        const experts = routeProbabilities(probs, await w.vector("exp_probs_b"), selected, 2.5);
        const routed = new Float32Array(embedding);
        for (const { id, weight } of experts) {
            const g = await project(w, "ffn_gate_exps", x, id * hidden, hidden);
            const u = await project(w, "ffn_up_exps", x, id * hidden, hidden);
            const y = await project(w, "ffn_down_exps", swiglu(g, u, weight, limit), id * embedding, embedding);
            for (let i = 0; i < embedding; i++) routed[i] += y[i];
        }
        return add(out, routed);
    }

    return {
        async begin(id, imageRow) {
            const vector = imageRow ?? await head.vector("token_embd", id);
            return { residual: flash ? embeddingStreams(vector) : vector, indices: null };
        },
        async block(w, token, layer, pos) {
            const { x, split } = await blockInput(w, "attn", token.residual);
            const attention = await (isKda(shape, layer) ? kda(w, state[layer], x) : dsa(w, state[layer], token, layer, pos, x));
            const after = flash ? hcPost(attention, token.residual, split) : add(token.residual, attention);
            const f = await blockInput(w, "ffn", after);
            const out = await ffn(w, f.x, layer);
            token.residual = flash ? hcPost(out, after, f.split) : add(after, out);
        },
        async logits(token) {
            const input = flash ? mixStreams(token.residual, [0.25, 0.25, 0.25, 0.25], embedding) : token.residual;
            return project(head, "output", norm(input, await head.vector("output_norm")));
        },
    };
}
