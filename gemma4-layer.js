import { createGemmaRotations, gemmaRotationTable, rotateGemmaRow } from "./gemma4-rope.js";
import { createGemmaHistory, gemmaAttentionBounds } from "./gemma4-attention.js";
import { gemmaMinFusedRows, gemmaTextBatch } from "./gemma4-prefill.js";
import { rms } from "./flash-layer.js";
import { gelu } from "./numeric.js";

export const gemmaPrefillRows = 32;

const add = (a, b) => a.map((x, i) => x + b[i]);

function rmsHeads(row, width, weights, epsilon) {
    const out = new Float32Array(row.length);
    for (let at = 0; at < row.length; at += width) out.set(rms(row.subarray(at, at + width), weights, epsilon), at);
    return out;
}

export function gemmaRope(row, width, position, inverseFrequencies) {
    return rotateGemmaRow(row, width, gemmaRotationTable(inverseFrequencies, [position]), 0);
}

export async function gemmaFrequencies(model, local) {
    const { widths, theta } = model.shape;
    const d = widths[+local];
    const divisors = local ? null : await model.head.vector("rope_freqs");
    if (divisors?.some((value) => value <= 0)) throw new Error("Invalid Gemma proportional RoPE factors.");
    return Float64Array.from({ length: d / 2 }, (_, i) => theta[+local] ** (-2 * i / d) / (divisors?.[i] ?? 1));
}

export function filterGemmaLogits(row, model) {
    const { softcap } = model.shape;
    if (softcap) for (let i = 0; i < row.length; i++) row[i] = softcap * Math.tanh(row[i] / softcap);
    for (const id of model.suppressed) row[id] = -Infinity;
    return row;
}

function greedyScore(value, softcap) {
    return softcap ? Math.fround(softcap * Math.tanh(value / softcap)) : value;
}

export function gemmaGreedyToken(row, { shape: { softcap }, suppressed }) {
    const mask = new Set(suppressed);
    let best = -1, rawMax = -Infinity, cappedMax = -Infinity;
    for (let id = 0; id < row.length; id++) {
        const value = row[id];
        if (!Number.isFinite(value)) throw new Error("Nonfinite Gemma resident decode result.");
        if (value <= rawMax || mask.has(id)) continue;
        rawMax = value;
        // The cap is monotone, but rounding it to f32 can turn a higher raw logit into a tie.
        const score = greedyScore(value, softcap);
        if (score > cappedMax) {
            best = id;
            cappedMax = score;
        }
    }
    if (best < 0) throw new Error("No finite output logits.");
    return best;
}

export function gemmaGreedyCandidate(tiles, softcap) {
    const metadata = new Uint32Array(tiles.buffer, tiles.byteOffset, tiles.length);
    let best = -Infinity, second = -Infinity, id = Infinity;
    for (let i = 0; i < tiles.length; i += 4) {
        if (metadata[i + 3]) throw new Error("Nonfinite Gemma resident decode result.");
        const leader = tiles[i], runnerUp = tiles[i + 1], token = metadata[i + 2];
        if (token === 0xffffffff) continue;
        if (leader > best || (leader === best && token < id)) {
            second = Math.max(best, runnerUp);
            best = leader;
            id = token;
        } else second = Math.max(second, leader);
    }
    if (id === Infinity) throw new Error("No finite output logits.");
    // A lower raw score can tie after rounding the cap. In that case the full row is needed.
    return softcap && second !== -Infinity && greedyScore(best, softcap) === greedyScore(second, softcap) ? null : id;
}

export async function gemmaEmbedding(model, id) {
    const scale = Math.sqrt(model.shape.embedding);
    return (await model.head.vector("token_embd", id)).map((value) => value * scale);
}

// Projection order is shared by the fused prefill and resident decode passes.
export function gemmaLayerTensors(layer, local) {
    return ["attn_q", "attn_k", ...(local ? ["attn_v"] : []), "attn_output",
        "ffn_gate", "ffn_up", "ffn_down"].map((name) => layer.tensor(name));
}

export function createGemmaDecoder(kernels, model, targetHistory, half = false, fusePaged = false, fourQuery = false) {
    let pagedFusions = 0;
    const { shape, head } = model, { embedding, epsilon, widths, sliding } = shape;
    const histories = sliding.map((local) => targetHistory
        ? targetHistory[+local]
        : createGemmaHistory(widths[+local], shape.kvHeads[+local], local ? shape.window : 0, half));
    const frequencies = [], rotations = createGemmaRotations();
    function layerParameters(layer, local, positions) {
        const schedule = frequencies[+local] ??= gemmaFrequencies(model, local);
        return Promise.all([
            schedule.then((freq) => rotations.get(freq, positions)),
            layer.vector("attn_q_norm"),
            targetHistory ? null : layer.vector("attn_k_norm"),
            layer.vector("post_attention_norm"),
            layer.vector("ffn_norm"),
            layer.vector("post_ffw_norm"),
            layer.vector("layer_output_scale"),
        ]);
    }

    function appendKv(history, positions, rows) {
        const { stride } = history;
        for (const [i, pos] of positions.entries()) {
            const at = i * stride;
            history.append(pos, rows.subarray(at, at + stride / 2), rows.subarray(at + stride / 2, at + stride));
        }
    }

    async function prefillGroup(rows, start, positions, queryTile) {
        if (rows.length < gemmaMinFusedRows) return null;
        const layers = [];
        for (let index = start; index < Math.min(start + 4, model.layers.length); index++) {
            const layer = model.layers[index], history = histories[index], local = sliding[index];
            if (!positions.every((position, i) => position === history.end + i)) break;
            const tensors = gemmaLayerTensors(layer, local);
            layers.push({ tensors, history, prepare: () => ({ owner: layer, epsilon, queryTile, parameters: layerParameters(layer, local, positions),
                attnScale: layer.vector("attn_norm") }) });
        }
        if (layers.length < 2) return null;
        const result = await kernels.gemmaPrefillLayers(layers, rows);
        if (!result) return null;
        for (const [index, kv] of result.kv.entries()) appendKv(layers[index].history, positions, kv);
        return { count: result.kv.length, rows: result.output };
    }

    async function block(layer, rows, index, positions, visionEnds, textPrefill = false, queryTile) {
        const local = sliding[index], width = widths[+local], history = histories[index];
        const project = (id, x) => kernels.gemmaMatvec(layer.tensor(id), x);
        const attnScale = await layer.vector("attn_norm");
        let normalized;
        const normalizedRows = () => normalized ??= rows.map((x) => rms(x, attnScale, epsilon));
        const names = targetHistory ? ["attn_q"] : local ? ["attn_q", "attn_k", "attn_v"] : ["attn_q", "attn_k"];
        const qkv = names.map((name) => layer.tensor(name));
        async function attentionProjections() {
            if (!targetHistory && kernels.gemmaQkv) {
                return kernels.gemmaQkv(qkv, normalizedRows());
            }
            const projected = [];
            for (const name of names) projected.push(await project(name, normalizedRows()));
            return projected;
        }
        const parameters = layerParameters(layer, local, positions);
        let projected, fullLayer = false;
        if (textPrefill && !targetHistory && rows.length >= gemmaMinFusedRows && (kernels.gemmaPrefillLayer || kernels.gemmaPrefillAttention) &&
            positions.every((position, i) => position === history.end + i)) {
            const tensors = [...qkv, layer.tensor("attn_output")], options = { owner: layer, history, parameters, epsilon, attnScale, queryTile };
            const residentPrefill = async () => {
                if (kernels.gemmaPrefillLayer) {
                    const ffn = ["ffn_gate", "ffn_up", "ffn_down"].map((name) => layer.tensor(name));
                    const result = await kernels.gemmaPrefillLayer([...tensors, ...ffn], rows, options);
                    if (result) {
                        fullLayer = true;
                        return result;
                    }
                }
                return kernels.gemmaPrefillAttention?.(tensors, normalizedRows(), options);
            };
            [projected] = await Promise.all([residentPrefill(), parameters]);
        }
        let attentionOutput, mixed;
        if (projected) {
            appendKv(history, positions, projected.kv);
            if (fullLayer) return projected.output;
            attentionOutput = projected.output;
        } else {
            const [[q, keys, values = keys], [{ data: phases }, qNorm, kNorm]] = await Promise.all([attentionProjections(), parameters]);
            const queries = q.map((q, i) => rotateGemmaRow(rmsHeads(q, width, qNorm, epsilon), width, phases, i));
            if (!targetHistory) {
                // Global K and V share a projection, not the subsequent normalization or RoPE.
                for (const [i, pos] of positions.entries()) {
                    history.append(pos, rotateGemmaRow(rmsHeads(keys[i], width, kNorm, epsilon), width, phases, i),
                        rmsHeads(values[i], width, null, epsilon));
                }
            }
            const ranges = positions.map((pos) => targetHistory
                ? [Math.max(0, local ? history.end - shape.window : 0), history.end]
                : gemmaAttentionBounds(pos, history.window, visionEnds?.get(pos) ?? pos + 1));
            mixed = await kernels.gemmaAttention(queries, history, ranges, textPrefill && rows.length > gemmaTextBatch, queryTile);
        }
        const [, , , postAttn, ffnScale, postFfn, [factor]] = await parameters;
        if (mixed && fusePaged && kernels.gemmaPagedFfn) {
            const tensors = ["attn_output", "ffn_gate", "ffn_up", "ffn_down"].map((name) => layer.tensor(name));
            const result = await kernels.gemmaPagedFfn(tensors, mixed, { rows, postAttn, ffnScale, postFfn, factor, epsilon });
            if (result) {
                pagedFusions++;
                return result;
            }
            // KV is already appended. Only replay the output projection and FFN.
        }
        attentionOutput ??= await project("attn_output", mixed);
        const residuals = attentionOutput.map((x, i) => add(rows[i], rms(x, postAttn, epsilon)));
        const ffn = residuals.map((x) => rms(x, ffnScale, epsilon));
        let down;
        // The text scheduler already checked the FFN limits. A bidirectional
        // image span can exceed them, so keep its conservative cutoff.
        if (kernels.gemmaFfn && (textPrefill || rows.length <= gemmaPrefillRows)) {
            down = await kernels.gemmaFfn(layer.tensor("ffn_gate"), layer.tensor("ffn_up"), layer.tensor("ffn_down"), ffn);
        } else {
            const gates = await project("ffn_gate", ffn), up = await project("ffn_up", ffn);
            const activated = gates.map((g, i) => g.map((x, j) => gelu(x, true) * up[i][j]));
            down = await project("ffn_down", activated);
        }
        return down.map((x, i) => add(residuals[i], rms(x, postFfn, epsilon)).map((value) => value * factor));
    }
    return {
        fourQuery, fusePaged, get pagedFusions() { return pagedFusions; },
        histories, block, prefillGroup: !targetHistory && kernels.gemmaPrefillLayers ? prefillGroup : null,
        async begin(id, media) {
            if (media) {
                if (media.length !== embedding) throw new Error("Gemma media rows must match the language embedding width.");
                return media;
            }
            return gemmaEmbedding(model, id);
        },
        async features(rows) {
            const norm = await head.vector("output_norm");
            return rows.map((row) => rms(row, norm, epsilon));
        },
        async logits(rows) {
            const out = await kernels.gemmaMatvec(head.tensor(model.tied ? "token_embd" : "output"), rows);
            return out.map((row) => filterGemmaLogits(row, model));
        },
        commit(position) {
            rotations.clear();
            for (const history of histories) history.commit(position);
        },
    };
}
