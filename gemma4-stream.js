import { wordBytes } from "./gpu-dispatch.js";

// One stream spans a projection, a QKV group or an entire gated FFN. The
// caller owns both storage buffers and maps its final output before cleanup.
export function createGemmaWeightStream(device, cache, plans, signal, make, limit = Infinity) {
    const source = cache?.stream;
    if (!limit || !source?.windowBytes || !plans.some(({ tiles }) => tiles > 1)) return null;
    const alignment = device.limits.minStorageBufferOffsetAlignment;
    function planBytes({ rows, tile, stride, tiles }) {
        const pitch = Math.ceil(tile * stride / alignment) * alignment;
        return (tiles - 1) * pitch + wordBytes((rows - (tiles - 1) * tile) * stride);
    }
    const slotBytes = Math.min(limit, source.windowBytes, device.limits.maxBufferSize, Math.max(...plans.map(planBytes)));
    const slots = [{}, {}];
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
            const slot = slots[cursor++ % slots.length];
            let waitMs;
            if (slot.done) {
                const start = performance.now();
                const error = await slot.done;
                if (error) throw error;
                waitMs = performance.now() - start;
            }
            signal?.throwIfAborted();
            slot.buffer ??= make(slotBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
            const bindings = slices.map((slice) => upload(slot.buffer, slice));
            command(first, last, (i) => bindings[i - first]);
            source.submitted(bytes, waitMs);
            // Capture completion now, while later submissions are still outside
            // this fence. The other slot can be uploaded and dispatched immediately.
            if (last < plan.tiles || plan !== plans.at(-1)) {
                slot.done = device.queue.onSubmittedWorkDone().then(
                    () => { slot.done = null; }, (error) => error);
            }
            return last;
        },
    };
}
