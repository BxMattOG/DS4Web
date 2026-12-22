import { embeddingStreams, rms, sigmoid, swiglu } from "./flash-layer.js";
import { qwenLinear } from "./qwen-weights.js";

const f32 = Math.fround;
const silu = (x) => f32(x * sigmoid(x));
const softplus = (x) => x > 20 ? x : Math.log1p(Math.exp(x));

export function createQwenHash(shape) {
    const { ngram, ngramHeads, pleEos, hash: { multipliers, offsets, widths } } = shape;
    const previous = Array(ngram - 1).fill(pleEos);
    return (token) => {
        const ids = [token];
        let cut = false;
        for (const id of previous) {
            cut ||= id === pleEos;
            ids.push(cut ? pleEos : id);
        }
        previous.unshift(token);
        previous.pop();
        const rows = new Uint32Array(offsets.length);
        let mixed = BigInt.asUintN(64, BigInt(ids[0]) * multipliers[0]);
        for (let n = 1; n < ngram; n++) {
            mixed ^= BigInt.asUintN(64, BigInt(ids[n]) * multipliers[n]);
            for (let i = (n - 1) * ngramHeads; i < n * ngramHeads; i++) {
                rows[i] = Number(offsets[i] + mixed % widths[i]);
            }
        }
        return rows;
    };
}

export function qwenSelectedRows(scores, visible, topK) {
    if (Math.floor(visible / 4) <= topK / 4) return Array.from({ length: visible }, (_, i) => i);
    const blocks = Array.from(scores.keys()).sort((a, b) => scores[b] - scores[a] || a - b)
        .slice(0, topK / 4).sort((a, b) => a - b);
    const chosen = blocks.flatMap((i) => [i * 4, i * 4 + 1, i * 4 + 2, i * 4 + 3]);
    for (let i = visible - visible % 4; i < visible; i++) chosen.push(i);
    return chosen;
}

export function createQwenPositions(spans) {
    return (position) => {
        let delta = 0;
        for (const { start, cols, rows } of spans) {
            const offset = position - start, count = cols * rows;
            if (offset < 0) break;
            if (offset < count) {
                const base = start + delta;
                return [base, base + Math.floor(offset / cols), base + offset % cols];
            }
            delta += Math.max(rows, cols) - count;
        }
        return position + delta;
    };
}

export function rotateQwen(input, size, frequencies, position) {
    const half = frequencies.length;
    for (let i = 0; i < half; i++) {
        const theta = (typeof position === "number" ? position : position[i % 3]) * frequencies[i];
        const c = f32(Math.cos(theta)), s = f32(Math.sin(theta));
        for (let start = 0; start < input.length; start += size) {
            const a = start + i, b = a + half;
            const x = input[a], y = input[b];
            input[a] = f32(x * c) - f32(y * s);
            input[b] = f32(x * s) + f32(y * c);
        }
    }
    return input;
}

function addResidual(residual, block, injection) {
    const output = residual.map((x, i) => x + f32(injection[Math.floor(i / block.length)] * block[i % block.length]));
    if (output.some((x) => !Number.isFinite(x))) throw new Error("Nonfinite Qwen residual.");
    return output;
}

function historyFor(width, length) {
    return Array.from({ length }, () => new Float32Array(width));
}

export function qwenConv(input, weights, history, taps, dilation) {
    const output = new Float32Array(input.length);
    for (let c = 0; c < input.length; c++) {
        let sum = weights[c * taps + taps - 1] * input[c];
        for (let k = 0; k < taps - 1; k++) sum += weights[c * taps + k] * history[k * dilation][c];
        output[c] = silu(f32(sum));
    }
    if (history.length) {
        history.shift();
        history.push(input);
    }
    return output;
}

function l2(input, width, scale) {
    for (let start = 0; start < input.length; start += width) {
        let squares = 0;
        for (let i = start; i < start + width; i++) squares += input[i] ** 2;
        const inv = f32(scale / Math.sqrt(f32(squares) + 1e-6));
        for (let i = start; i < start + width; i++) input[i] *= inv;
    }
}

export function createQwenDecoder(kernels, model, imageSpans = []) {
    const { shape, head } = model;
    const { embedding, streams, rotary, ropeBase, epsilon, heads, kvHeads, width, hidden, selected,
        linearConv, linearWidth, linearKeyHeads, linearValueHeads, indexHeads, indexWidth, indexTopK } = shape;
    const frequencies = Float32Array.from({ length: rotary / 2 }, (_, i) => ropeBase ** (-2 * i / rotary));
    const angleAt = createQwenPositions(imageSpans);
    const rope = (input, size, position) => rotateQwen(input, size, frequencies, angleAt(position));
    const hash = createQwenHash(shape);
    const pleHistory = historyFor(embedding * streams, (shape.pleConv - 1) * shape.ngram);
    const states = model.layers.map((_, i) => qwenLinear(shape, i) ? {} : { keys: [], values: [], pooled: [], tail: [] });
    const project = (w, id, x, start, count) => kernels.matvec(w.tensor(id), x, start, count, { floatQ8: true, floatK: true });
    const norm = (x, weights) => rms(x, weights, epsilon);

    function groupedNorm(input, weights, size) {
        const normalized = new Float32Array(input.length);
        for (let start = 0; start < input.length; start += size) {
            const scale = weights.length === size ? weights : weights.subarray(start, start + size);
            normalized.set(norm(input.subarray(start, start + size), scale), start);
        }
        return normalized;
    }

    async function mix(w, name, residual, inject = true) {
        const normalized = groupedNorm(residual, await w.vector(`${name}_norm`), embedding);
        const low = (await project(w, `${name}_down`, normalized)).map((x) => silu(x / streams));
        const gates = (await project(w, `${name}_up`, low)).map(sigmoid);
        const mixed = Float32Array.from({ length: embedding }, (_, i) => {
            let sum = 0;
            for (let h = 0; h < streams; h++) {
                const j = h * embedding + i;
                sum += normalized[j] * gates[j];
            }
            return sum / streams;
        });
        const injection = inject ? (await project(w, `${name}_inject`, normalized)).map((x) => 2 * sigmoid(x / streams)) : null;
        return { mixed, injection };
    }

    async function ple(w, residual, id) {
        const rows = hash(id);
        const emb = new Float32Array(embedding);
        const embeddings = await Promise.all(Array.from(rows, (row) => head.vector("ngrams", row)));
        for (const [i, values] of embeddings.entries()) emb.set(values, i * shape.ngramWidth);
        const key = groupedNorm(await project(w, "ple_key", emb), await w.vector("ple_norm_key"), embedding);
        const query = groupedNorm(residual, await w.vector("ple_norm_query"), embedding);
        const value = await project(w, "ple_value", emb);
        const gated = new Float32Array(residual.length);
        for (let h = 0; h < streams; h++) {
            let dot = 0;
            const start = h * embedding;
            for (let i = start; i < start + embedding; i++) dot += key[i] * query[i];
            const score = f32(dot / Math.sqrt(embedding));
            const gate = sigmoid(Math.sign(score) * Math.sqrt(Math.max(Math.abs(score), 1e-6)));
            for (let i = 0; i < embedding; i++) gated[start + i] = gate * value[i];
        }
        const normalized = groupedNorm(gated, await w.vector("ple_norm_conv"), embedding);
        const conv = qwenConv(normalized, await w.plainTable("ple_conv1d"), pleHistory, shape.pleConv, shape.ngram);
        return residual.map((x, i) => x + f32(gated[i] + conv[i]));
    }

    async function linear(w, state, x) {
        const qkv = await project(w, "attn_qkv", x);
        if (!state.step) {
            state.step = kernels.createGdpState({ qkHeads: linearKeyHeads, qkWidth: linearWidth,
                valueHeads: linearValueHeads, valueHeadWidth: linearWidth, householder: 1, cyclicHeads: true });
            state.history = historyFor(qkv.length, linearConv - 1);
        }
        const conv = qwenConv(qkv, await w.plainTable("ssm_conv1d"), state.history, linearConv, 1);
        const size = linearKeyHeads * linearWidth;
        const q = conv.subarray(0, size), k = conv.subarray(size, 2 * size), v = conv.subarray(2 * size);
        l2(q, linearWidth, 1 / Math.sqrt(linearWidth));
        l2(k, linearWidth, 1);
        const a = await project(w, "ssm_alpha", x), beta = (await project(w, "ssm_beta", x)).map(sigmoid);
        const weight = await w.vector("ssm_a"), dt = await w.vector("ssm_dt");
        const decay = a.map((value, i) => Math.exp(weight[i] * softplus(f32(value + dt[i]))));
        const out = groupedNorm(await state.step(q, k, v, decay, beta), await w.vector("ssm_norm"), linearWidth);
        const gate = await project(w, "attn_gate", x);
        return project(w, "ssm_out", out.map((value, i) => value * sigmoid(gate[i])));
    }

    async function attention(w, state, x, position) {
        if (state.keys.length !== position) throw new Error("Qwen KV cache position disagrees with decode position.");
        const qg = await project(w, "attn_q", x);
        const q = new Float32Array(heads * width), gate = new Float32Array(q.length);
        const qNorm = await w.vector("attn_q_norm");
        for (let h = 0; h < heads; h++) {
            q.set(norm(qg.subarray(h * 2 * width, h * 2 * width + width), qNorm), h * width);
            gate.set(qg.subarray(h * 2 * width + width, (h + 1) * 2 * width), h * width);
        }
        rope(q, width, position);
        const k = groupedNorm(await project(w, "attn_k", x), await w.vector("attn_k_norm"), width);
        state.keys.push(rope(k, width, position));
        state.values.push(await project(w, "attn_v", x));
        state.tail.push(await project(w, "indexer.k_proj", x));
        if (state.tail.length === 4) {
            const pooled = Float32Array.from({ length: indexWidth }, (_, i) =>
                (state.tail[0][i] + state.tail[1][i] + state.tail[2][i] + state.tail[3][i]) / 4);
            state.pooled.push(rope(norm(pooled, await w.vector("indexer.k_norm")), indexWidth, position - 3));
            state.tail.length = 0;
        }
        let scores = [];
        if (state.pooled.length > indexTopK / 4) {
            const query = groupedNorm(await project(w, "indexer.q_proj", x), await w.vector("indexer.q_norm"), indexWidth);
            scores = await kernels.indexScores(rope(query, indexWidth, position), state.pooled,
                new Float32Array(indexHeads).fill(1), indexWidth);
        }
        const ids = qwenSelectedRows(scores, position + 1, indexTopK);
        const stride = kvHeads * width;
        const keys = new Float32Array(ids.length * stride), values = new Float32Array(keys.length);
        for (const [i, id] of ids.entries()) {
            keys.set(state.keys[id], i * stride);
            values.set(state.values[id], i * stride);
        }
        const output = await kernels.attention(q, keys, null, width, width, values, kvHeads);
        return project(w, "attn_output", output.map((v, i) => v * sigmoid(gate[i])));
    }

    async function moe(w, x) {
        const logits = await project(w, "ffn_gate_inp", x);
        const ids = Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a] || a - b).slice(0, selected);
        const probs = ids.map((i) => Math.exp(logits[i] - logits[ids[0]]));
        const mass = probs.reduce((sum, p) => sum + p, 0);
        const output = new Float32Array(embedding);
        const downWidth = w.tensor("ffn_down_exps").columns;
        for (const [i, id] of ids.entries()) {
            const gate = await project(w, "ffn_gate_exps", x, id * hidden, hidden);
            const up = await project(w, "ffn_up_exps", x, id * hidden, hidden);
            const mid = new Float32Array(downWidth);
            mid.set(swiglu(gate, up, 1, 0));
            const down = await project(w, "ffn_down_exps", mid, id * embedding, embedding);
            const weight = f32(probs[i] / mass);
            for (let j = 0; j < embedding; j++) output[j] += f32(weight * down[j]);
        }
        const sg = await project(w, "ffn_gate_shexp", x);
        const su = await project(w, "ffn_up_shexp", x);
        const shared = await project(w, "ffn_down_shexp", swiglu(sg, su, 1, 0));
        const [sharedGate] = await project(w, "ffn_gate_inp_shexp", x);
        return output.map((value, i) => value + f32(sigmoid(sharedGate) * shared[i]));
    }

    return {
        async begin(id, imageRow) {
            return { id, residual: embeddingStreams(imageRow ?? await head.vector("token_embd", id)) };
        },
        async block(weights, token, layer, position) {
            let residual = token.residual;
            if (layer === shape.pleLayer) residual = await ple(weights, residual, token.id);
            const attn = await mix(weights, "hc_attn", residual);
            const state = states[layer];
            const out = await (qwenLinear(shape, layer) ? linear(weights, state, attn.mixed) :
                attention(weights, state, attn.mixed, position));
            residual = addResidual(residual, out, attn.injection);
            const ffn = await mix(weights, "hc_ffn", residual);
            token.residual = addResidual(residual, await moe(weights, ffn.mixed), ffn.injection);
        },
        async logits(token) {
            return project(head, "output", (await mix(head, "output_hc", token.residual, false)).mixed);
        },
    };
}
