import { expandHalf, gemmaKvRowBytes, storeHalf } from "./gemma4-kv-format.js";
import { computeShader, storageLimit, WebGpuMemoryError } from "./gpu-dispatch.js";

export const kvPageRows = 128;
const pageBatchBytes = 16 * 1024 ** 2;

export function gemmaAttentionBounds(position, window, visionEnd = position + 1) {
    return window
        ? [Math.max(0, position + 1 - window), Math.min(visionEnd, position + window)]
        : [0, position + 1];
}

export function createGemmaHistory(width, heads, window, half = false) {
    const stride = width * heads * 2, pages = new Map();
    let start = 0, end = 0, protectedPrefix;
    const neededStart = (position) => Math.max(0, window ? position - window : 0);
    const pageStart = (position) => Math.floor(position / kvPageRows) * kvPageRows;
    function truncate(position) {
        end = position;
        for (const [first, page] of pages) {
            if (first >= end) pages.delete(first);
            else if (window && first + kvPageRows <= end - window) {
                if (protectedPrefix && first < protectedPrefix.end && first + kvPageRows > protectedPrefix.start) {
                    protectedPrefix.pages.set(first, page);
                }
                pages.delete(first);
                start = Math.max(start, first + kvPageRows);
            }
        }
    }
    function canRewind(position, includeProtected = true) {
        if (!Number.isSafeInteger(position) || position < 0 || position > end) return false;
        const from = neededStart(position);
        if (from >= start) return true;
        if (!includeProtected || !protectedPrefix || from < protectedPrefix.start || position > protectedPrefix.end) return false;
        for (let first = pageStart(from); first < Math.min(start, position); first += kvPageRows) {
            if (!protectedPrefix.pages.has(first)) return false;
        }
        return true;
    }
    return {
        width, heads, window, stride, half,
        get end() { return end; },
        append(position, key, value) {
            if (position !== end || key.length !== stride / 2 || value.length !== key.length) throw new Error("Invalid Gemma KV append.");
            const first = Math.floor(position / kvPageRows) * kvPageRows;
            if (!pages.has(first)) pages.set(first, half ? new Uint16Array(kvPageRows * stride) : new Float32Array(kvPageRows * stride));
            const page = pages.get(first), offset = (position - first) * stride;
            if (half) {
                storeHalf(page, offset, key);
                storeHalf(page, offset + key.length, value);
            } else {
                page.set(key, offset);
                page.set(value, offset + key.length);
            }
            end++;
        },
        commit(position) {
            if (position > end || position < end - 1) throw new Error("Invalid Gemma KV commit.");
            truncate(position);
        },
        // An interrupted batch may have appended a different number of rows
        // in each layer. Keep the protected prompt pages for the next turn.
        discardUncommitted(position) {
            if (!canRewind(position, false)) throw new Error("Cannot discard committed Gemma history.");
            truncate(position);
        },
        canRewind,
        rewindReserveBytes(position, promptEnd, maxEnd) {
            if (!window) return 0;
            const from = neededStart(position);
            if (from < start) return Infinity;
            const end = Math.min(Math.ceil(promptEnd / kvPageRows) * kvPageRows, pageStart(maxEnd - window));
            return Math.max(0, end - pageStart(from)) * gemmaKvRowBytes(this);
        },
        protectRewind(position, promptEnd) {
            if (window) protectedPrefix = { start: neededStart(position), end: promptEnd, pages: new Map() };
        },
        releaseRewind() { protectedPrefix = undefined; },
        rewind(position) {
            if (!canRewind(position)) throw new Error("Cannot rewind evicted Gemma KV history.");
            const from = neededStart(position);
            if (from < start) {
                for (let first = pageStart(from); first < Math.min(start, position); first += kvPageRows) {
                    pages.set(first, protectedPrefix.pages.get(first));
                }
                start = Math.max(protectedPrefix.start, pageStart(from));
            }
            protectedPrefix = undefined;
            truncate(position);
        },
        *range(from, to) {
            for (const [pos, values] of this.storageRange(from, to)) {
                yield [pos, half ? expandHalf(values) : values];
            }
        },
        *storageRange(from, to) {
            if (from < 0 || from >= to || to > end) throw new Error("Invalid Gemma KV range.");
            if (from < start) throw new Error("Missing Gemma KV page.");
            for (let first = Math.floor(from / kvPageRows) * kvPageRows; first < to; first += kvPageRows) {
                const page = pages.get(first);
                if (!page) throw new Error("Missing Gemma KV page.");
                const start = Math.max(first, from), count = Math.min(first + kvPageRows, to) - start;
                const begin = (start - first) * stride;
                yield [start, page.subarray(begin, begin + count * stride)];
            }
        },
        restore(first, rows, position) {
            if (end !== 0 || first !== Math.max(0, window ? position - window : 0) ||
                position !== first + rows.length / stride) throw new Error("Invalid Gemma KV checkpoint span.");
            start = end = first;
            for (let at = 0; at < rows.length; at += stride) {
                this.append(end, rows.subarray(at, at + stride / 2), rows.subarray(at + stride / 2, at + stride));
            }
        },
    };
}

export function gemmaKvBytes(shape, tokens, batch, half = false) {
    return shape.sliding.reduce((total, local) => {
        const rows = local ? Math.min(tokens, shape.window + batch + kvPageRows - 1) : tokens;
        return total + Math.ceil(rows / kvPageRows) * kvPageRows * shape.widths[+local] * shape.kvHeads[+local] * (half ? 4 : 8);
    }, 0);
}

// One optional pipeline handles fused rings and paged summaries. The module
// is loaded only for a qualifying text batch. Builds are shared per device.
export async function createGemmaQueryTile(device, half, profiler) {
    const limits = device.limits;
    if (!(limits.maxComputeInvocationsPerWorkgroup >= 128 && limits.maxComputeWorkgroupSizeX >= 128 &&
        limits.maxComputeWorkgroupStorageSize >= 11 * 1024)) return null;
    const shader = computeShader(device, "gemma4-query-tile");
    const entry = "gemma_attend_four", constants = { kv_half: +half };
    const pipeline = await shader.pipeline(entry, constants);
    const begin = profiler ? (encoder) => profiler.begin(encoder, "attentionKv") : undefined;
    const run = await shader.lazyVector(entry, constants, begin)();
    return { pipeline, run };
}

export async function createGemmaAttention(device, signal, profiler) {
    const { lazyVector } = computeShader(device, "gemma4-attention");
    const formats = [];
    const begin = profiler ? (encoder) => profiler.begin(encoder, "attentionKv") : undefined;
    return async (queries, history, ranges, wideText = false, queryTile) => {
        const half = Boolean(history.half);
        const run = formats[+half] ??= pagedAttention(device, lazyVector, signal, half, begin);
        return run(queries, history, ranges, wideText, queryTile);
    };
}

function pagedAttention(device, lazyVector, signal, half, begin) {
    const constants = { kv_half: +half };
    const bindingLimit = storageLimit(device.limits);
    const parallelPrefill = device.limits.maxComputeInvocationsPerWorkgroup >= 128 && device.limits.maxComputeWorkgroupSizeX >= 128;
    const pageRows = { ...constants, attention_page_rows: kvPageRows };
    const runSingle = lazyVector("gemma_attend", constants, begin);
    const runPrefill = lazyVector("gemma_attend_prefill", pageRows, begin);
    const runWindow = lazyVector("gemma_attend_prefill", { ...constants, attention_page_rows: 0 }, begin);
    const runBatch = lazyVector("gemma_attend_batch", pageRows, begin);
    let batchLimit = Math.min(8, device.limits.maxComputeWorkgroupsPerDimension);
    return async function attention(queries, history, ranges, wideText, queryTile) {
        const { width, heads } = history, queryWidth = queries[0].length, qHeads = queryWidth / width;
        const stride = width + 2, slices = queries.length * qHeads;
        if (!Number.isInteger(qHeads) || qHeads % heads || width > 512) throw new Error("Invalid Gemma attention shape.");
        const input = new Uint32Array(queries.length * (queryWidth + 2)), data = new Float32Array(input.buffer);
        let first = Infinity, end = 0;
        for (const [i, query] of queries.entries()) {
            const at = i * (queryWidth + 2), [low, high] = ranges[i];
            data.set(query, at);
            input.set([low, high], at + queryWidth);
            first = Math.min(first, low);
            end = Math.max(end, high);
        }
        const prefill = parallelPrefill && queries.length >= 8 && end - first >= kvPageRows;
        // Keep the existing page groups and CPU merge order even when the
        // four-query kernel also serves short spans (fewer than 128 keys).
        const tile = queries.length >= 8 && queryTile;
        const workRows = tile ? Math.ceil(queries.length / 4) : queries.length;
        const wholeWindow = prefill && queries.length >= 16 && bindingLimit >= pageBatchBytes;
        const merged = new Float32Array(slices * stride);
        const pageBytes = kvPageRows * gemmaKvRowBytes(history);
        // With 192 global queries, input and both result buffers alone take
        // 18 MiB. Keep up to eight pages per readback on the wider text path.
        const windowBudget = wideText ? 2 * pageBatchBytes : pageBatchBytes;
        const batchSize = () => wholeWindow
            ? Math.max(1, Math.min(batchLimit, Math.floor(bindingLimit / pageBytes),
                Math.floor((windowBudget - input.byteLength - 2 * merged.byteLength) / pageBytes)))
            : Math.max(1, Math.min(batchLimit, Math.floor(bindingLimit / Math.max(pageBytes, merged.byteLength)),
                Math.floor((pageBatchBytes - input.byteLength) / (pageBytes + 2 * merged.byteLength))));
        function merge(partial) {
            for (let base = 0; base < merged.length; base += stride) {
                const m = base + width, d = m + 1;
                if (partial[d] === 0) continue;
                if (!(partial[d] > 0) || !Number.isFinite(partial[m])) throw new Error("Nonfinite Gemma attention score.");
                if (merged[d] === 0) {
                    merged.set(partial.subarray(base, base + stride), base);
                    continue;
                }
                const peak = Math.max(merged[m], partial[m]);
                const a = Math.exp(merged[m] - peak), b = Math.exp(partial[m] - peak);
                for (let i = base; i < m; i++) merged[i] = a * merged[i] + b * partial[i];
                merged[m] = peak;
                merged[d] = a * merged[d] + b * partial[d];
            }
        }
        function geometry(start) {
            return tile ? Uint32Array.of(width, qHeads, heads, start, wholeWindow ? 0 : kvPageRows, 0)
                : Uint32Array.of(width, qHeads, heads, start);
        }
        async function attend(pages) {
            signal?.throwIfAborted();
            if (pages.length > 1 && batchLimit > 1) {
                const length = pages.reduce((sum, [, kv]) => sum + kv.length, 0);
                const slab = half ? new Uint16Array(length) : new Float32Array(length);
                let offset = 0;
                for (const [, kv] of pages) {
                    slab.set(kv, offset);
                    offset += kv.length;
                }
                let partials;
                try {
                    const run = tile?.run ?? await (wholeWindow ? runWindow() : prefill ? runPrefill() : runBatch());
                    const start = pages[0][0];
                    signal?.throwIfAborted();
                    const summaries = wholeWindow ? 1 : pages.length;
                    partials = await run(slab, input, geometry(start), [qHeads, workRows, summaries], merged.length * summaries);
                } catch (error) {
                    if (!(error instanceof WebGpuMemoryError)) throw error;
                    console.warn("Not enough WebGPU memory for batched Gemma attention; processing one page at a time.", error);
                    batchLimit = 1;
                }
                if (partials) {
                    // Visit summaries in the original chronological order.
                    for (let at = 0; at < partials.length; at += merged.length) merge(partials.subarray(at, at + merged.length));
                    return;
                }
            }
            for (const [start, kv] of pages) {
                signal?.throwIfAborted();
                const run = tile?.run ?? await (prefill ? runPrefill() : runSingle());
                signal?.throwIfAborted();
                merge(await run(kv, input, geometry(start), [qHeads, workRows], merged.length));
            }
        }
        let pages = [];
        for (const page of history.storageRange(first, end)) {
            pages.push(page);
            if (pages.length === batchSize()) {
                await attend(pages);
                pages = [];
            }
        }
        if (pages.length) await attend(pages);
        const output = queries.map(() => new Float32Array(queryWidth));
        for (let i = 0; i < slices; i++) {
            const base = i * stride, denominator = merged[base + width + 1];
            if (!(denominator > 0 && Number.isFinite(denominator))) throw new Error("Invalid Gemma attention denominator.");
            const out = output[Math.floor(i / qHeads)], head = (i % qHeads) * width;
            for (let j = 0; j < width; j++) out[head + j] = merged[base + j] / denominator;
            if (!out.subarray(head, head + width).every(Number.isFinite)) throw new Error("Nonfinite Gemma attention result.");
        }
        return output;
    };
}
