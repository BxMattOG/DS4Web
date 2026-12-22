import { mixStreams, rms, sigmoid } from "./flash-layer.js";
import { glmIndexNorm } from "./glm-layer.js";

const f32 = Math.fround;

function silu(value) {
    return f32(value * sigmoid(value));
}

export function mistralSquaredRelu(input, clamp) {
    return input.map((value) => {
        const positive = Math.max(0, clamp > 0 ? f32(clamp * Math.tanh(f32(value / clamp))) : value);
        return positive * positive;
    });
}

export function mistralWrite(input, update, write, retain, forget) {
    return input.map((value, i) => {
        const h = Math.floor(i / update.length);
        const keep = f32(1 - f32(forget * sigmoid(-retain[h])));
        const inject = 2 * sigmoid(write[h]);
        return f32(keep * value) + f32(inject * update[i % update.length]);
    });
}

export function mistralRoute(logits, biases, count, scale, biasSpace) {
    const scores = logits.map((value, i) => (biasSpace === "logit" ? value : sigmoid(value)) + biases[i]);
    const selected = Array.from(scores.keys()).sort((a, b) => scores[b] - scores[a] || a - b).slice(0, count);
    const logs = selected.map((i) => {
        const x = logits[i];
        return x >= 0 ? -Math.log1p(Math.exp(-x)) : x - Math.log1p(Math.exp(x));
    });
    const peak = Math.max(...logs);
    const weights = logs.map((v) => Math.exp(v - peak));
    const sum = weights.reduce((total, v) => total + v, 0);
    return selected.map((id, i) => ({ id, weight: f32(scale * weights[i] / sum) }));
}

function convolve(input, filter, history, width) {
    const out = input.map((x, i) => {
        const offset = i * width;
        let sum = 0;
        for (let t = 0; t < history.length; t++) sum = f32(sum + f32(filter[offset + t] * history[t][i]));
        return silu(f32(sum + f32(filter[offset + width - 1] * x)));
    });
    if (history.length) {
        history.shift();
        history.push(input);
    }
    return out;
}

function normalizeHeads(data, width, scale) {
    for (let start = 0; start < data.length; start += width) {
        let squares = 0;
        for (let i = start; i < start + width; i++) squares += data[i] ** 2;
        const inv = f32(scale / Math.sqrt(f32(squares) + 1e-6));
        for (let i = start; i < start + width; i++) data[i] *= inv;
    }
}

const attentionCache = () => ({ k: [], v: [], index: [] });

function mistralOps(kernels, shape) {
    const { width, indexHeads, indexWidth, indexTopK, clamp } = shape;
    const precision = { floatQ8: true, floatK: true };
    async function project(w, name, rows, start, count) {
        const tensor = w.tensor(name);
        return rows.length === 1 ? [await kernels.matvec(tensor, rows[0], start, count, precision)] :
            kernels.matvecBatch(tensor, rows, start, count, precision);
    }
    const norm = (x, weights) => rms(x, weights, shape.epsilon);
    async function normalize(w, name, rows) {
        const gain = await w.vector(name);
        return rows.map((x) => norm(x, gain));
    }

    async function stageAttention(w, cache, rows, pos, sparse) {
        if (cache.k.length !== pos || cache.v.length !== pos || (sparse && cache.index.length !== pos)) {
            throw new Error("Mistral KV cache position disagrees with decode position.");
        }
        cache.k.push(...await project(w, "attn_k", rows));
        cache.v.push(...await project(w, "attn_v", rows));
        if (sparse) {
            const keys = await project(w, "idx_wk", rows);
            const gain = await w.vector("idx_k_norm"), bias = await w.vector("idx_k_norm_bias");
            cache.index.push(...keys.map((k) => glmIndexNorm(k, gain, bias)));
        }
    }

    async function readAttention(w, cache, rows, pos, sparse) {
        const q = await project(w, "attn_q", rows);
        let indexQueries, indexWeights;
        const firstSparse = sparse ? Math.max(0, indexTopK - pos) : rows.length;
        if (firstSparse < rows.length) {
            const tail = rows.slice(firstSparse);
            const gain = await w.vector("idx_q_norm"), bias = await w.vector("idx_q_norm_bias");
            indexQueries = await project(w, "idx_wq_b", tail.map((x) => glmIndexNorm(x, gain, bias)));
            indexWeights = await project(w, "idx_weights", tail);
        }
        const mixed = [];
        for (const [i, query] of q.entries()) {
            const visible = pos + i + 1;
            let selected;
            if (i >= firstSparse) {
                const slot = i - firstSparse;
                const weights = indexWeights[slot].map((v) => v / Math.sqrt(indexHeads * indexWidth));
                const keys = visible === cache.index.length ? cache.index : cache.index.slice(0, visible);
                const scores = await kernels.indexScores(indexQueries[slot], keys, weights, indexWidth);
                selected = Array.from(scores.keys()).sort((a, b) => scores[b] - scores[a] || a - b).slice(0, indexTopK);
            }
            const count = selected?.length ?? visible;
            const keys = new Float32Array(count * width), values = new Float32Array(keys.length);
            for (let j = 0; j < count; j++) {
                const id = selected ? selected[j] : j;
                keys.set(cache.k[id], j * width);
                values.set(cache.v[id], j * width);
            }
            mixed.push(await kernels.attention(query, keys, null, width, width, values));
        }
        return project(w, "attn_output", mixed);
    }

    async function dense(w, rows) {
        return kernels.mistralFfn(w.tensor("ffn_up"), w.tensor("ffn_down"), rows, clamp);
    }

    async function moe(w, source, shared) {
        const gate = await project(w, "ffn_gate_inp", source), bias = await w.vector("ffn_exp_probs_b");
        const routes = gate.map((row) => mistralRoute(row, bias, shape.selected, shape.routedScale, shape.biasSpace));
        const input = await project(w, "moe_down_proj", source);
        const sums = await kernels.mistralFfn(w.tensor("ffn_up_exps"), w.tensor("ffn_down_exps"), input, clamp, routes);
        const routed = await project(w, "moe_up_proj", await normalize(w, "moe_up_norm", sums));
        const regular = await kernels.mistralFfn(w.tensor("ffn_up_shexp"), w.tensor("ffn_down_shexp"), shared, clamp);
        return routed.map((x, i) => x.map((value, j) => value + regular[i][j]));
    }

    return { project, normalize, norm, stageAttention, readAttention, dense, moe };
}

export function createMistralDecoder(kernels, model) {
    const { shape, head } = model;
    const { blocks, embedding, streams, indexHeads, forget, qkHeads, qkWidth, valueHeads,
        valueHeadWidth, householder, conv, lowerBound } = shape;
    const ops = mistralOps(kernels, shape);
    const { project, normalize, norm } = ops;
    const caches = blocks.map((kind) => kind.startsWith("M") ? { gdp: null } :
        kind.startsWith("*") ? attentionCache() : null);

    async function read(weights, kind, rows) {
        const gates = (await weights.vector(`${kind}_read`)).map(sigmoid);
        return rows.map((row) => mixStreams(row, gates, embedding));
    }

    async function gdp(weights, cache, rows, snapshotFirst) {
        const wave = qkHeads * qkWidth, channels = valueHeads * valueHeadWidth;
        if (!cache.gdp) {
            cache.gdp = {
                run: kernels.createGdpState(shape),
                past: [wave, householder * wave, householder * channels].map((size) =>
                    Array.from({ length: conv - 1 }, () => new Float32Array(size))),
            };
        }
        const signals = [], filters = [];
        for (const kind of ["q", "k", "v"]) {
            filters.push(await weights.plainTable(`gdp_${kind}_conv`));
            signals.push(await project(weights, `gdp_${kind}`, rows));
        }
        const rawDecay = await project(weights, "gdp_decay", rows);
        const aLog = await weights.vector("gdp_a_log");
        const bias = await weights.vector("gdp_dt_bias");
        const beta = await project(weights, "gdp_beta", rows), gate = await project(weights, "gdp_gate", rows);
        const group = channels / qkHeads;
        const learned = await weights.vector("gdp_o_norm"), outputs = [];
        for (const [i, decayRow] of rawDecay.entries()) {
            const [q, k, v] = signals.map((batch, j) => convolve(batch[i], filters[j], cache.gdp.past[j], conv));
            normalizeHeads(q, qkWidth, 1 / Math.sqrt(qkWidth));
            normalizeHeads(k, qkWidth, 1);
            const decay = decayRow.map((value, j) => {
                const z = f32(value + bias[j]);
                const softplus = Math.max(z, 0) + Math.log1p(Math.exp(-Math.abs(z)));
                const log = -Math.exp(aLog[j]) * softplus;
                return Math.exp(lowerBound < 0 ? Math.max(log, lowerBound) : log);
            });
            const mixed = await cache.gdp.run(q, k, v, decay, beta[i].map(sigmoid));
            if (snapshotFirst && i === 0) {
                await cache.gdp.run.save();
                cache.gdp.savedPast = cache.gdp.past.map((history) => history.slice());
            }
            const gated = mixed.map((value, j) => value * silu(gate[i][j]));
            for (let start = 0; start < channels; start += group) {
                gated.set(norm(gated.subarray(start, start + group), learned.subarray(start, start + group)), start);
            }
            outputs.push(gated);
        }
        return project(weights, "gdp_out", outputs);
    }

    const input = async (w, kind, rows) => normalize(w, `${kind}_norm`, await read(w, kind, rows));
    async function update(w, kind, rows, values) {
        const write = await w.vector(`${kind}_write`), retain = await w.vector(`${kind}_retain`);
        return rows.map((x, i) => mistralWrite(x, values[i], write, retain, forget));
    }

    async function blockRows(weights, tokens, layer, position, snapshotFirst = false) {
        const block = blocks[layer], before = tokens.map(({ residual }) => residual);
        let rows = before;
        if (block !== "-") {
            const x = await input(weights, "attn", rows), cache = caches[layer];
            let out;
            if (block.startsWith("M")) out = await gdp(weights, cache, x, snapshotFirst);
            else {
                await ops.stageAttention(weights, cache, x, position, Boolean(indexHeads));
                out = await ops.readAttention(weights, cache, x, position, Boolean(indexHeads));
            }
            rows = await update(weights, "attn", rows, out);
        }
        if (block === "-") {
            rows = await update(weights, "ffn", rows, await ops.dense(weights, await input(weights, "ffn", rows)));
        } else if (block.endsWith("E")) {
            const source = await input(weights, "moe_sc", before), shared = await input(weights, "ffn", rows);
            rows = await update(weights, "ffn", rows, await ops.moe(weights, source, shared));
        }
        for (const [i, residual] of rows.entries()) {
            if (residual.some((value) => !Number.isFinite(value))) throw new Error(`Nonfinite Mistral 5 residual after block ${layer}.`);
            tokens[i].residual = residual;
        }
    }
    const features = async (tokens) => normalize(head, "output_norm", await read(head, "output_wide", tokens.map(({ residual }) => residual)));
    const logitsRows = (rows) => project(head, "output", rows);

    return {
        async begin(id, imageRow) {
            const vector = imageRow ?? await head.vector("token_embd", id);
            const residual = new Float32Array(streams * embedding);
            for (let i = 0; i < streams; i++) residual.set(vector, i * embedding);
            return { residual };
        },
        block: (weights, token, layer, position) => blockRows(weights, [token], layer, position),
        blockRows, features, logitsRows,
        async settlePair(position, accept) {
            for (const cache of caches) {
                if (!cache) continue;
                if (cache.gdp) {
                    if (!accept) {
                        await cache.gdp.run.restore();
                        cache.gdp.past = cache.gdp.savedPast;
                    }
                    cache.gdp.savedPast = null;
                } else if (!accept) {
                    cache.k.length = cache.v.length = position + 1;
                    if (indexHeads) cache.index.length = position + 1;
                }
            }
        },
        async logits(token) {
            return (await logitsRows(await features([token])))[0];
        },
    };
}

export function createMistralDraft(kernels, model) {
    const { head, shape, mtp } = model;
    const w = mtp.weights, ops = mistralOps(kernels, shape), cache = attentionCache();
    const add = (a, b) => a.map((x, i) => x + b[i]);
    return async (previous, id, predict = true) => {
        if (!predict && !mtp.attention) return;
        const cat = new Float32Array(2 * shape.embedding);
        cat.set(ops.norm(await head.vector("token_embd", id), await w.vector("enorm")));
        cat.set(ops.norm(previous, await w.vector("hnorm")), shape.embedding);
        let [x] = await ops.project(w, "eh_proj", [cat]);
        const shortcut = predict && mtp.shortcut ? ops.norm(x, await w.vector("moe_sc_norm")) : null;
        if (mtp.attention) {
            const position = cache.k.length, normed = await ops.normalize(w, "attn_norm", [x]);
            await ops.stageAttention(w, cache, normed, position, mtp.indexer);
            if (!predict) return;
            const [update] = await ops.readAttention(w, cache, normed, position, mtp.indexer);
            x = add(x, update);
        }
        const ffn = await ops.normalize(w, "ffn_norm", [x]);
        const [update] = mtp.moe ? await ops.moe(w, shortcut ? [shortcut] : ffn, ffn) : await ops.dense(w, ffn);
        const normed = ops.norm(add(x, update), await w.vector("shared_head_norm"));
        return (await ops.project(head, "output", [normed]))[0];
    };
}
