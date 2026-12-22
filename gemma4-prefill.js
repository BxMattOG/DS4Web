import { storageLimit } from "./gpu-dispatch.js";

export const gemmaGpuKvBudget = 1024 ** 3;
export const gemmaPrefillSlabLimit = 32 * 1024 ** 2;

// One text prefill owns these buffers. The host history remains authoritative
// through cache misses, cancellation, checkpoint restores and subsequent turns.
export function createGemmaPrefillKv(device, promptRows, batchRows, budget = gemmaGpuKvBudget) {
    const slabs = new Map();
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
        // Fused prefill needs at least eight rows. Global attention must also
        // fit the entire next batch in one storage binding.
        return batch >= 8 && (window > 0 || end + batch <= rows);
    }
    function acquire({ history, first, end, window, stride, historyBytes, kvBytes }, usage) {
        const previous = slabs.get(history);
        if (previous) return previous;

        // Every query in the batch must see its own window, including the first
        // query, which can still need window - 1 rows from the previous batch.
        const rowBytes = stride * 4, next = end + historyBytes / rowBytes;
        const rows = Math.min(promptRows - first, window ? window - 1 + batchRows : promptRows,
            Math.floor(max / rowBytes));
        const size = rows * rowBytes;
        if (!canContinue(next, window, rows) || size < kvBytes || size > budget - bytes) return null;
        const buffer = device.createBuffer({ size, usage });
        const slab = { buffer, rows, origin: first, end: -1 };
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
    return { acquire, commit, release, stats, get bytes() { return bytes; } };
}

// Absolute row numbers in [first, end + batch) occupy at most one ring.
// The shader sees the absolute position corresponding to physical slot zero.
export function bindGemmaPrefillKv(device, geometry, make, retained) {
    const { history, first, end, stride, kvBytes, historyBytes } = geometry;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const rowBytes = stride * 4;
    const slab = retained?.acquire(geometry, usage);
    const buffer = slab?.buffer ?? make(kvBytes, usage);
    const rows = slab?.rows ?? kvBytes / rowBytes;
    const prefixBytes = (end - first) * rowBytes;
    let base = first;
    const reuse = slab?.end === end;
    if (reuse) {
        base = first - (first - slab.origin) % rows;
    } else {
        // Cold layer, restored prompt or a gap filled by a non-fused batch.
        if (slab) slab.origin = first;
        if (prefixBytes) {
            for (const [pos, values] of history.range(first, end)) {
                device.queue.writeBuffer(buffer, (pos - first) * rowBytes, values);
                if (retained) retained.stats.uploadedBytes += values.byteLength;
            }
        }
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
