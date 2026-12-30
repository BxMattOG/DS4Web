import { wordBytes } from "./gpu-dispatch.js";

// One stream spans a projection, a QKV group or an entire gated FFN. The
// caller owns both storage buffers and maps its final output before cleanup.
export function createGemmaWeightStream(device, cache, plans, signal, make, limit = Infinity, depth = 2) {
    if (depth !== 2 && depth !== 4 && depth !== 6) throw new RangeError("Invalid Gemma stream depth.");
    const group = depth / 2;
    const source = cache?.stream;
    if (!limit || !source?.windowBytes || !plans.some(({ tiles }) => tiles > 1)) return null;
    const alignment = device.limits.minStorageBufferOffsetAlignment;
    function planBytes({ rows, tile, stride, tiles }) {
        const pitch = Math.ceil(tile * stride / alignment) * alignment;
        return (tiles - 1) * pitch + wordBytes((rows - (tiles - 1) * tile) * stride);
    }
    const slotBytes = Math.min(limit, source.windowBytes, device.limits.maxBufferSize, Math.max(...plans.map(planBytes)));
    const buffers = [], fences = [];
    let cursor = 0, next;
    const prefetch = (plan, first) => plan && source.prefetch(plan, first, slotBytes, alignment);

    function upload(buffer, { offset, data, bytes }) {
        const whole = bytes - bytes % 4;
        if (whole) device.queue.writeBuffer(buffer, offset, data, 0, whole);
        if (whole < bytes) {
            const tail = new Uint8Array(4);
            tail.set(data.subarray(whole));
            device.queue.writeBuffer(buffer, offset + whole, tail);
        }
        // Tiled prefill uses arrayLength to find the last valid row.
        return { buffer, offset, size: wordBytes(bytes) };
    }

    return {
        get used() { return cursor > 0; },
        async submit(plan, first, command) {
            if (!source.windowBytes) return first;
            const ticket = next ?? prefetch(plan, first);
            next = null;
            if (!ticket) return first;
            if (ticket.plan !== plan || ticket.first !== first) throw new Error("Unexpected Gemma weight window.");
            if (!await source.take(ticket)) return first;
            const { last, slices, bytes } = ticket;
            // Start the next read before waiting for a slot or issuing this upload.
            next = last < plan.tiles ? prefetch(plan, last) : prefetch(plans[plans.indexOf(plan) + 1], 0);
            // writeBuffer and command submission share one FIFO queue. Reuse
            // two physical buffers even when the benchmark allows two groups
            // of 2 or 3 windows in flight. Throttle before starting group N+2.
            const slot = cursor % 2, fence = Math.floor(cursor / group) % 2;
            let waitMs;
            if (cursor % group === 0 && fences[fence]) {
                const start = performance.now();
                const error = await fences[fence];
                if (error) throw error;
                waitMs = performance.now() - start;
            }
            signal?.throwIfAborted();
            // Mark the stream as used before allocating, so a first-buffer
            // failure can retry through ordinary tile uploads.
            cursor++;
            const buffer = buffers[slot] ??= make(slotBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
            const bindings = slices.map((slice) => upload(buffer, slice));
            command(first, last, (i) => bindings[i - first]);
            // The final output mapping already waits for the last group.
            const checkpoint = cursor % group === 0 && (last < plan.tiles || plan !== plans.at(-1));
            source.submitted(bytes, waitMs, checkpoint);
            if (checkpoint) {
                fences[fence] = device.queue.onSubmittedWorkDone().then(
                    () => { fences[fence] = null; }, (error) => error);
            }
            return last;
        },
    };
}
