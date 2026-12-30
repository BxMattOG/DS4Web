import { gemmaKvRowBytes } from "./gemma4-kv-format.js";
import { kvPageRows } from "./gemma4-attention.js";
import { storageLimit } from "./gpu-dispatch.js";

export const gemmaGpuKvBudget = 1024 ** 3;
export const gemmaTextBatch = 96;
export const gemmaMinFusedRows = 8;
export const gemmaGlobalPageRows = 512;
export const gemmaPrefillSlabLimit = 32 * 1024 ** 2;

// Match the decoder's initial ring size so a short prompt has space for the
// next token without allocating a full window up front.
export function gemmaRingRows(position, window, capacity) {
    return Math.min(capacity, window, Math.max(kvPageRows, 2 ** Math.ceil(Math.log2(position + 1))));
}

// Both phases use absolute positions modulo the ring size. Global pages and
// temporary linear buffers can instead start at a nonzero absolute position.
export function uploadGemmaKv(device, history, start, end, buffer, rows, origin = 0) {
    if (start >= end) return;
    const { stride } = history;
    for (const [pos, values] of history.storageRange(start, end)) {
        const slot = (pos - origin) % rows, tail = Math.min(values.length, (rows - slot) * stride);
        device.queue.writeBuffer(buffer, slot * gemmaKvRowBytes(history), values.subarray(0, tail));
        if (tail < values.length) device.queue.writeBuffer(buffer, 0, values.subarray(tail));
    }
}

// One text prefill owns these buffers. The host history remains authoritative
// through cache misses, cancellation, checkpoint restores and subsequent turns.
export function createGemmaPrefillKv(device, promptRows, batchRows, budget = gemmaGpuKvBudget, decodeTotal = 0) {
    const slabs = new Map(), handoff = decodeTotal > promptRows;
    budget = Math.min(budget, gemmaGpuKvBudget);
    const max = Math.min(storageLimit(device.limits), gemmaPrefillSlabLimit);
    const stats = { uploadedBytes: 0, reusedBytes: 0, peakBytes: 0 };
    let bytes = 0;
    function release() {
        for (const { buffer } of slabs.values()) buffer.destroy();
        slabs.clear();
        bytes = 0;
        budget = 0;
        return stats;
    }
    function canContinue(end, window, rows) {
        const batch = Math.min(batchRows, promptRows - end);
        // A short final batch runs outside fused prefill. Decode can still
        // use the slab and upload just those rows from the host.
        return (batch >= gemmaMinFusedRows || handoff) && (window > 0 || end + batch <= rows);
    }
    function acquire({ history, first, end, window, historyBytes, kvBytes }, usage) {
        const previous = slabs.get(history);
        if (previous) return previous;

        // Every query in the batch must see its own window, including the first
        // query, which can still need window - 1 rows from the previous batch.
        const rowBytes = gemmaKvRowBytes(history), next = end + historyBytes / rowBytes;
        const prefillRows = Math.min(promptRows - first, window ? window - 1 + batchRows : promptRows);
        const decodeRows = !handoff ? 0 : window ? gemmaRingRows(promptRows, window, decodeTotal)
            : Math.min(decodeTotal, Math.ceil(promptRows / gemmaGlobalPageRows) * gemmaGlobalPageRows);
        const rows = Math.min(Math.max(prefillRows, decodeRows), Math.floor(max / rowBytes));
        const size = rows * rowBytes;
        if (!canContinue(next, window, rows) || size < kvBytes || size > budget - bytes) return null;
        const buffer = device.createBuffer({ size, usage });
        const slab = { buffer, rows, end: -1 };
        slabs.set(history, slab);
        bytes += size;
        stats.peakBytes = Math.max(stats.peakBytes, bytes);
        return slab;
    }
    function commit(history, end) {
        const slab = slabs.get(history);
        if (canContinue(end, history.window, slab.rows)) {
            slab.end = end;
        } else {
            // A long prompt can outgrow the global slab well before prefill ends.
            slabs.delete(history);
            bytes -= slab.buffer.size;
            slab.buffer.destroy();
        }
    }
    function takeForDecode(histories, capacity, pageRows, owned) {
        const selected = new Map();
        // Keep the entire planned decode capacity available. Sliding rings may
        // include up to one batch of overlap beyond the ordinary window.
        let spare = gemmaGpuKvBudget - histories.reduce((sum, h) =>
            sum + gemmaKvRowBytes(h) * Math.min(capacity, h.window || capacity), 0);
        for (const history of histories) {
            const slab = slabs.get(history);
            if (!handoff || !slab || history.end !== promptRows || slab.end < 0 ||
                slab.end > promptRows || promptRows - slab.end >= gemmaMinFusedRows) continue;
            const { window } = history, rowBytes = gemmaKvRowBytes(history);
            if (window) {
                if (slab.rows < Math.min(window, promptRows + 1)) continue;
            } else {
                // Global pages are storage bindings into the same allocation.
                // A short final binding is legal only at the end of capacity.
                if (slab.rows < capacity && slab.rows % pageRows !== 0) continue;
                if ((pageRows * rowBytes) % device.limits.minStorageBufferOffsetAlignment !== 0) continue;
            }
            const extra = Math.max(0, slab.buffer.size - rowBytes * Math.min(capacity, window || capacity));
            if (extra > spare) continue;
            spare -= extra;
            slabs.delete(history);
            owned.add(slab.buffer);
            selected.set(history, slab);
        }
        release();
        return selected;
    }
    return { acquire, commit, takeForDecode, release, stats, get bytes() { return bytes; } };
}

// Absolute row numbers in [first, end + batch) occupy at most one ring.
// The shader sees the absolute position corresponding to physical slot zero.
export function bindGemmaPrefillKv(device, geometry, make, retained) {
    const { history, first, end, kvBytes, historyBytes } = geometry;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const rowBytes = gemmaKvRowBytes(history);
    const slab = retained?.acquire(geometry, usage);
    const buffer = slab?.buffer ?? make(kvBytes, usage);
    const rows = slab?.rows ?? kvBytes / rowBytes;
    const prefixBytes = (end - first) * rowBytes;
    const base = slab ? first - first % rows : first;
    const reuse = slab?.end === end;
    if (!reuse) {
        // Cold layer, restored prompt or a gap filled by a non-fused batch.
        uploadGemmaKv(device, history, first, end, buffer, rows, base);
        if (retained) retained.stats.uploadedBytes += prefixBytes;
    }
    const slot = (end - base) % rows;
    return {
        buffer, base, slot,
        read(encoder, target, offset) {
            const tail = Math.min(historyBytes, (rows - slot) * rowBytes);
            encoder.copyBufferToBuffer(buffer, slot * rowBytes, target, offset, tail);
            if (tail < historyBytes) encoder.copyBufferToBuffer(buffer, 0, target, offset + tail, historyBytes - tail);
        },
        commit() {
            if (slab) retained.commit(history, end + historyBytes / rowBytes);
            if (reuse) retained.stats.reusedBytes += prefixBytes;
        },
    };
}
