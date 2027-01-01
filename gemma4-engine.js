import { sampleFlashToken } from "./flash-engine.js";
import { flashRowBytes } from "./flash-kernels.js";
import { gemmaKvBytes } from "./gemma4-attention.js";
import { createGemmaDecoder, gemmaLayerTensors, gemmaPrefillRows } from "./gemma4-layer.js";
import { gemmaMinFusedRows, gemmaTextBatch } from "./gemma4-prefill.js";
import { createGemmaTokenizer } from "./gemma4-tokenizer.js";
import { WebGpuMemoryError } from "./gpu-dispatch.js";

const maxRewindReserveBytes = 512 * 1024 ** 2;

export function gemmaBatchEnd(start, total, visionEnds, batch = gemmaPrefillRows) {
    if (visionEnds.has(start)) return visionEnds.get(start);
    const end = Math.min(total, start + batch);
    // Move one aligned group to the final text batch so both can use fused layers.
    if (!visionEnds.size && batch > gemmaPrefillRows && end < total && total - end < gemmaMinFusedRows) {
        return end - gemmaMinFusedRows;
    }
    for (let i = start + 1; i < end; i++) if (visionEnds.has(i)) return i;
    return end;
}

// Only count projections scanned once per batch. A vocabulary head that
// spills on its own does not make wider prefill worthwhile.
function hasPartialWeightBudget({ layers, shape }, limit) {
    if (!(limit > 0)) return false;
    let bytes = 0;
    for (const [i, layer] of layers.entries()) {
        for (const { type, columns, rows } of gemmaLayerTensors(layer, shape.sliding[i])) {
            bytes += rows * flashRowBytes(type, columns);
            if (bytes > limit) return true;
        }
    }
    return false;
}

// Try caps in ascending order. Keep the smaller allocation on a tie.
export function gemmaWideBatch(shape, fresh, total, half, kvLimit, choices) {
    let best = gemmaTextBatch;
    for (const rows of choices) {
        if (Math.ceil(fresh / rows) < Math.ceil(fresh / best) &&
            gemmaKvBytes(shape, total, rows, half) <= kvLimit) best = rows;
    }
    return best;
}

// Bound concurrent GGUF slices even on the wider text prefill path.
export const gemmaEmbeddingReads = 4;

export async function gemmaPrefillEmbeddings(decoder, tokens, positions, embeddings, signal) {
    const rows = new Array(tokens.length), byId = new Map();
    for (const [i, id] of tokens.entries()) {
        const media = embeddings.get(positions[i]);
        if (media) {
            signal?.throwIfAborted();
            // Different media positions can have the same placeholder ID.
            rows[i] = await decoder.begin(id, media);
        } else if (byId.has(id)) byId.get(id).push(i);
        else byId.set(id, [i]);
    }

    // Share an iterator so a slow file slice never blocks other free readers.
    // The first layer reads these rows without modifying them.
    const pending = byId.entries();
    let failed = false;
    async function read() {
        for (const [id, indices] of pending) {
            if (failed) return;
            signal?.throwIfAborted();
            try {
                const row = await decoder.begin(id);
                for (const i of indices) rows[i] = row;
            } catch (error) {
                failed = true;
                throw error;
            }
        }
    }
    await Promise.all(Array.from({ length: Math.min(gemmaEmbeddingReads, byId.size) }, read));
    signal?.throwIfAborted();
    return rows;
}

export async function generateGemma(kernels, model, {
    messages, thinking = false, maxTokens, temperature = 0, topP = 1, minP = 0.05, random = Math.random,
    gemmaMedia = [], assistant, checkpoint, promptCache, kvLimit = 1024 ** 3, signal, onProgress, onToken, onCheckpoint, onOptimization,
    onPrefillStart, onPrefillEnd, onPromptLogits, gemmaHalfKv = false, gemmaReplyKv = "off",
    gemmaPagedFusion = false, gemmaWidePrefill = false, gemmaFourQuery = false,
}) {
    if (!Number.isSafeInteger(maxTokens) || maxTokens < 1) throw new Error("Set a positive generation length.");
    if (!(Number.isFinite(temperature) && temperature >= 0 && topP > 0 && topP <= 1 && minP >= 0 && minP <= 1)) {
        throw new Error("Invalid sampling settings.");
    }
    const tokenizer = promptCache ? (promptCache.tokenizer ??= createGemmaTokenizer(model)) : createGemmaTokenizer(model);
    const experiment = promptCache && !gemmaMedia.length && !assistant ? gemmaReplyKv : "off";
    const keepEmptyThought = !thinking && (experiment === "markers" || experiment === "markers-only");
    const replyIds = experiment === "exact" || experiment === "markers" ? [] : null;
    const { ids, embeddings, visionEnds, replyStart } = tokenizer.chat(messages, thinking, gemmaMedia, { keepEmptyThought });
    const total = ids.length + maxTokens;
    const half = Boolean(gemmaHalfKv);
    const fusePaged = Boolean(gemmaPagedFusion && !gemmaMedia.length && !assistant);
    const fourQuery = Boolean(gemmaFourQuery && !gemmaMedia.length && !assistant);
    const newDecoder = () => createGemmaDecoder(kernels, model, undefined, half, fusePaged, fourQuery);
    if (total > model.context) throw new Error(`Prompt and generation exceed Gemma's ${model.context}-token context.`);
    let maxBatch = gemmaPrefillRows;
    const vision = new Map();
    for (const [start, end] of visionEnds) {
        for (let i = start; i < end; i++) vision.set(i, end);
        maxBatch = Math.max(maxBatch, end - start);
    }
    if (gemmaKvBytes(model.shape, total, maxBatch, half) > kvLimit) {
        throw new Error("Gemma KV memory budget exceeded. Shorten the prompt, media, or generation limit.");
    }
    let textBatch = gemmaPrefillRows;
    if (!gemmaMedia.length && kernels.gemmaPrefillRows > textBatch) {
        const rows = kernels.gemmaPrefillRows;
        if (gemmaKvBytes(model.shape, total, rows, half) <= kvLimit) textBatch = rows;
        else if (rows > gemmaTextBatch && gemmaKvBytes(model.shape, total, gemmaTextBatch, half) <= kvLimit) {
            textBatch = gemmaTextBatch;
        }
    }
    let previous = promptCache?.prefix;
    if (promptCache) promptCache.prefix = null;
    let decoder, position = 0, hidden, reusedReplyTokens = 0;
    if (previous && !gemmaMedia.length && previous.decoder.histories[0].half === half &&
        previous.decoder.fusePaged === fusePaged && previous.decoder.fourQuery === fourQuery) {
        const length = Math.min(ids.length, previous.ids.length);
        let match = 0;
        while (match < length && ids[match] === previous.ids[match]) match++;
        const canRewind = (n) => previous.decoder.histories.every((history) => history.canRewind(n));
        // Only the old prompt has a saved scoring row. If a new prompt ends
        // inside the answer, evaluate its last token again to get that row.
        if (match === ids.length && match < previous.ids.length) match--;
        if (replyIds && previous.replyIds && match === previous.ids.length) {
            let end = match;
            const limit = Math.min(ids.length - 1, match + previous.replyIds.length);
            while (end < limit && ids[end] === previous.replyIds[end - match]) end++;
            // An edited reply can land in a gap between protected and live pages.
            // Keep the original prompt match if that longer prefix was evicted.
            if (end > match && canRewind(end)) match = end;
        }
        if (match > 0 && canRewind(match)) {
            decoder = previous.decoder;
            const restored = decoder.histories.some((history) => !history.canRewind(match, false));
            for (const history of decoder.histories) history.rewind(match);
            position = match;
            reusedReplyTokens = Math.max(0, match - previous.ids.length);
            if (position === ids.length) hidden = previous.hidden;
            onCheckpoint?.(`Reused ${position} prompt tokens from in-memory KV.`);
            if (restored) onCheckpoint?.("Restored protected sliding KV pages for the matching prompt.");
        }
    }
    if (previous && !decoder) for (const history of previous.decoder.histories) history.releaseRewind();
    previous = null;
    const reusedPromptTokens = position;
    decoder ??= newDecoder();
    if (checkpoint && !position && !gemmaMedia.length) {
        try {
            const saved = await checkpoint.read(model, ids, decoder);
            if (saved) {
                ({ position, hidden } = saved);
                onCheckpoint?.(`Reused ${position} prompt tokens from the disk KV checkpoint.`);
            }
        } catch (error) {
            signal?.throwIfAborted();
            onCheckpoint?.(`Disk KV checkpoint skipped: ${error.message}`);
            decoder = newDecoder();
        }
    }
    if (promptCache && !gemmaMedia.length) {
        const headroom = kvLimit - gemmaKvBytes(model.shape, total, Math.max(maxBatch, textBatch), half);
        const reserve = decoder.histories.reduce((bytes, history) => bytes + history.rewindReserveBytes(replyStart, ids.length, total), 0);
        if (reserve > 0 && reserve <= Math.min(headroom, maxRewindReserveBytes)) {
            // Preserve a rewind reservation the default batch could afford.
            for (const history of decoder.histories) history.protectRewind(replyStart, ids.length);
            kvLimit -= reserve;
        }
    }
    // Both in-memory rewind and disk restore can change the best cap.
    const fresh = ids.length - position;
    if (gemmaWidePrefill && !assistant && !gemmaMedia.length && textBatch === gemmaTextBatch && fresh > textBatch) {
        const choices = kernels.gemmaWideRows?.(model.shape.hidden) ?? [];
        const rows = gemmaWideBatch(model.shape, fresh, total, half, kvLimit, choices);
        if (rows > textBatch && hasPartialWeightBudget(model, kernels.gemmaWeightLimit?.())) {
            textBatch = rows;
            onOptimization?.(`Using up to ${rows} rows for ${fresh} new tokens in Gemma prefill.`);
        }
    }
    const resumed = position, priorFusions = decoder.pagedFusions;
    const saveEnd = checkpoint && !gemmaMedia.length
        ? checkpoint.saveLength?.(model, ids.length, half) ?? ids.length : 0;
    async function saveCheckpoint(row) {
        try {
            const saved = await checkpoint.write(model, ids.slice(0, saveEnd), decoder, row);
            if (saved) onCheckpoint?.(saveEnd === ids.length ? `Saved a local KV checkpoint for ${saveEnd} prompt tokens.`
                : `Saved a local KV checkpoint for the first ${saveEnd} of ${ids.length} prompt tokens.`);
        } catch (error) {
            signal?.throwIfAborted();
            onCheckpoint?.(`Could not save the disk KV checkpoint: ${error.message}`);
        }
    }
    const shared = [false, true].map((local) => decoder.histories[model.shape.sliding.lastIndexOf(local)]);
    const draft = assistant ? createGemmaDecoder(kernels, assistant, shared) : null;
    const stats = draft ? { proposed: 0, accepted: 0, rollbacks: 0 } : null;

    let tile, fourQueryBatches = 0;
    async function evaluate(tokens, first, stage, current, count, prefix, queryTile) {
        signal?.throwIfAborted();
        // The paged suffix repeats these layouts on each decode step.
        if (stage === "decode") kernels.beginGemmaProjections?.(first);
        const positions = tokens.map((_, i) => first + i);
        const textPrefill = stage === "prefill" && !gemmaMedia.length;
        let rows = [];
        if (prefix) {
            rows.push(prefix.row);
        } else if (stage === "prefill" && tokens.length > 1) {
            rows = await gemmaPrefillEmbeddings(decoder, tokens, positions, embeddings, signal);
        } else {
            for (const [i, id] of tokens.entries()) rows.push(await decoder.begin(id, embeddings.get(positions[i])));
        }
        for (let layer = prefix?.layers ?? 0; layer < model.layers.length;) {
            signal?.throwIfAborted();
            onProgress?.({ stage, first: stage === "prefill" ? first + 1 : undefined,
                current, total: count, layer, layers: model.layers.length });
            const fused = textPrefill ? await decoder.prefillGroup?.(rows, layer, positions, queryTile) : null;
            if (fused) {
                rows = fused.rows;
                layer += fused.count;
            } else {
                rows = await decoder.block(model.layers[layer], rows, layer, positions, vision, textPrefill, queryTile);
                layer++;
            }
        }
        return rows;
    }
    async function output(rows, stage, current, count) {
        signal?.throwIfAborted();
        onProgress?.({ stage, current, total: count, layer: model.layers.length, layers: model.layers.length });
        return decoder.logits(rows);
    }
    const handoff = !draft && !gemmaMedia.length && maxTokens > 1 && Boolean(kernels.gemmaResident);
    let prefillKv, decodeKv, completed = false;
    function beginPrefill() {
        const remaining = ids.length - position;
        if (!gemmaMedia.length && (remaining > textBatch || (handoff && remaining >= gemmaMinFusedRows))) {
            kernels.beginGemmaPrefill?.(ids.length, textBatch, { decodeTotal: handoff ? total : 0 });
        }
    }
    onPrefillStart?.(resumed);
    try {
        beginPrefill();
        while (position < ids.length) {
            const end = gemmaBatchEnd(position, ids.length, visionEnds, textBatch);
            const eligible = fourQuery && end - position >= gemmaMinFusedRows;
            if (eligible && tile === undefined) {
                signal?.throwIfAborted();
                try {
                    tile = await kernels.gemmaQueryTile?.(half) ?? null;
                } catch (error) {
                    signal?.throwIfAborted();
                    console.warn("Unable to compile Gemma four-query attention.", error);
                    tile = null;
                }
                if (!tile) onOptimization?.("Four-query attention unavailable. Using standard prefill.");
            }
            const queryTile = eligible ? tile : null;
            let rows;
            try {
                rows = await evaluate(ids.slice(position, end), position, "prefill", end, ids.length, undefined, queryTile);
                if (queryTile) fourQueryBatches++;
            } catch (error) {
                if (!(error instanceof WebGpuMemoryError) || end - position <= gemmaPrefillRows) throw error;
                signal?.throwIfAborted();
                // No layer can evict host pages until commit. Drop every GPU
                // ring, since its writes may already have wrapped over old KV.
                kernels.releaseGemmaPrefillScratch?.();
                for (const history of decoder.histories) history.discardUncommitted(position);
                textBatch = end - position > gemmaTextBatch ? gemmaTextBatch : gemmaPrefillRows;
                onOptimization?.(`Low WebGPU memory. Retrying Gemma prefill in ${textBatch}-row batches.`);
                beginPrefill();
                continue;
            }
            // The cutoff may fall inside a batch. Use its own hidden row and
            // write the visible history before commit can evict sliding pages.
            if (position < saveEnd && saveEnd <= end && saveEnd < ids.length) {
                const [row] = await decoder.features([rows[saveEnd - position - 1]]);
                await saveCheckpoint(row);
            }
            position = end;
            decoder.commit(position);
            if (end === ids.length) [hidden] = await decoder.features([rows.at(-1)]);
        }
        completed = true;
    } finally { prefillKv = kernels.releaseGemmaPrefillScratch?.(completed && handoff); }
    let logits;
    const promptHidden = hidden;
    const sample = (row) => sampleFlashToken(row, temperature, { topP, minP, random });
    const text = new TextDecoder("utf-8", { ignoreBOM: true });
    let generated = 0, residentSteps = 0, residentPairs = 0, residentKernel, reason = "length", pending, resident;
    let partialSteps = 0, partialLayers = 0;
    let chainGreedy = temperature === 0;
    function emit(id) {
        generated++;
        replyIds?.push(id);
        onToken?.({ text: text.decode(tokenizer.bytes(id), { stream: true }), id, generated });
    }
    async function startResident() {
        const state = await kernels.gemmaResident(model, decoder.histories, total, onOptimization);
        if (state?.decodeKv) {
            decodeKv ??= { reusedBytes: 0, uploadedBytes: 0 };
            decodeKv.reusedBytes += state.decodeKv.reusedBytes;
            decodeKv.uploadedBytes += state.decodeKv.uploadedBytes;
        }
        return state;
    }
    try {
        onPrefillEnd?.();
        if (checkpoint && !gemmaMedia.length && resumed !== position) {
            if (saveEnd === position) await saveCheckpoint(hidden);
            else if (!saveEnd) onCheckpoint?.("Disk KV checkpoint skipped: this prefix exceeds the 256 MiB disk limit.");
        }
        [logits] = await output([hidden], "prefill", ids.length, ids.length);
        onPromptLogits?.(logits);
        while (generated < maxTokens) {
            signal?.throwIfAborted();
            const id = pending ?? sample(logits);
            pending = undefined;
            if (tokenizer.stop(id)) {
                reason = "eos";
                break;
            }
            emit(id);
            if (generated === maxTokens) break;
            if (resident && position >= resident.capacity) {
                resident.destroy();
                onOptimization?.(`Gemma reached the resident KV limit (${resident.capacity} context tokens); continuing with paged decode.`);
                resident = null;
            }
            if (!draft && !gemmaMedia.length && kernels.gemmaResident && resident !== null) {
                try {
                    resident ??= await startResident();
                    if (resident) {
                        onProgress?.({ stage: "resident", current: generated + 1, total: maxTokens, prefixLayers: resident.prefixLayers });
                        if (chainGreedy && resident.preferGreedyPairs && resident.stepPair &&
                            maxTokens - generated >= 2 && position + 1 < resident.capacity) {
                            let pair;
                            try {
                                pair = await resident.stepPair(id, position, tokenizer.stop);
                            } catch (error) {
                                if (!(error instanceof WebGpuMemoryError)) throw error;
                                pair = { retry: true, error };
                                onOptimization?.("Not enough WebGPU memory for greedy pairing; retrying one token at a time.");
                            }
                            signal?.throwIfAborted();
                            if (pair?.next) {
                                const { next } = pair;
                                position += next.length;
                                decoder.commit(position);
                                residentSteps += next.length;
                                residentPairs++;
                                residentKernel = resident.kernel;
                                if (next.length === 2) emit(next[0]);
                                pending = next.at(-1);
                                continue;
                            }
                            if (pair?.retry) {
                                // A tentative step may have overwritten sliding GPU rows. Start again from host KV.
                                chainGreedy = false;
                                resident.destroy(pair.error);
                                resident = await startResident();
                                onOptimization?.("Greedy pair not committed; using the exact single-token path.");
                            }
                        }
                        if (resident?.stepPrefix) {
                            const row = await resident.stepPrefix(id, position);
                            if (row !== null) {
                                const layers = resident.prefixLayers;
                                const rows = await evaluate([id], position, "decode", generated + 1, maxTokens, { row, layers });
                                [logits] = await output(await decoder.features(rows), "decode", generated + 1, maxTokens);
                                decoder.commit(++position);
                                partialSteps++;
                                partialLayers = layers;
                                residentKernel = resident.kernel;
                                continue;
                            }
                        } else if (resident) {
                            const next = await resident.step(id, position, temperature === 0);
                            if (next !== null) {
                                if (typeof next === "number") pending = next;
                                else logits = next;
                                decoder.commit(++position);
                                residentSteps++;
                                residentKernel = resident.kernel;
                                continue;
                            }
                        }
                        onOptimization?.("GPU-resident Gemma decode ended when weights were evicted; using paged decode.");
                    }
                } catch (error) {
                    if (!(error instanceof WebGpuMemoryError)) throw error;
                    // The suffix or output head can also run out of memory after the prefix
                    // has appended KV. Discard this single uncommitted row before replay.
                    if (resident?.stepPrefix) decoder.commit(position);
                    resident?.destroy(error);
                    resident = null;
                    onOptimization?.("Not enough WebGPU memory for Gemma resident state; using paged decode.");
                }
                resident?.destroy();
                resident = null;
            }
            let proposal;
            if (draft) {
                onProgress?.({ stage: "draft", current: generated + 1, total: maxTokens });
                const input = new Float32Array(2 * model.shape.embedding);
                input.set(await decoder.begin(id));
                input.set(hidden, model.shape.embedding);
                let rows = await kernels.gemmaMatvec(assistant.head.tensor("pre"), [input]);
                for (const [layer, weights] of assistant.layers.entries()) {
                    signal?.throwIfAborted();
                    rows = await draft.block(weights, rows, layer, [position]);
                }
                const [draftLogits] = await draft.logits(await draft.features(rows));
                proposal = sampleFlashToken(draftLogits, 0);
                stats.proposed++;
            }
            const pair = proposal !== undefined && !tokenizer.stop(proposal);
            const stage = draft ? "verify" : "decode";
            const rows = await evaluate(pair ? [id, proposal] : [id], position, stage, generated + 1, maxTokens);
            const features = await decoder.features(rows);
            const next = await output(features, stage, generated + 1, maxTokens);
            if (!draft) {
                [hidden] = features;
                [logits] = next;
                decoder.commit(++position);
                continue;
            }
            const chosen = sample(next[0]);
            if (chosen === proposal) stats.accepted++;
            if (pair && chosen === proposal) {
                position += 2;
                decoder.commit(position);
                hidden = features[1];
                logits = next[1];
                emit(proposal);
            } else {
                decoder.commit(++position);
                if (pair) stats.rollbacks++;
                [hidden] = features;
                pending = chosen;
            }
        }
    } finally {
        kernels.endGemmaProjections?.();
        kernels.releaseGemmaHandoff?.();
        resident?.destroy();
    }
    const tail = text.decode();
    if (tail) onToken?.({ text: tail, generated });
    signal?.throwIfAborted();
    if (promptCache && !gemmaMedia.length) {
        promptCache.prefix = { ids, hidden: promptHidden, decoder };
        if (replyIds) {
            // A length stop usually leaves the last emitted token unevaluated.
            // position counts committed rows, including both steps of a greedy pair.
            replyIds.length = position - ids.length;
            promptCache.prefix.replyIds = replyIds;
        }
    }
    return { generated, reason, promptTokens: ids.length, ...(stats ? { mtp: stats } : {}),
        ...(reusedPromptTokens ? { reusedPromptTokens } : {}),
        ...(fourQuery ? { fourQueryBatches } : {}),
        ...(fusePaged ? { pagedFusions: decoder.pagedFusions - priorFusions } : {}),
        ...(replyIds || keepEmptyThought ? { reusedReplyTokens, keepEmptyThought } : {}),
        ...(prefillKv?.uploadedBytes || prefillKv?.reusedBytes ? { prefillKv } : {}),
        ...(decodeKv ? { decodeKv } : {}),
        ...(partialSteps ? { partialSteps, partialLayers, residentKernel } : {}),
        ...(residentPairs ? { residentPairs } : {}),
        ...(residentSteps ? { residentSteps, residentKernel } : {}) };
}
