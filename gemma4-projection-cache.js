// Scoped to paged decode within a reply. The existing stream owns scheduling
// and caps each of the two staging slots separately at 16 MiB. The limit
// below covers activations, readback and uniforms across cached layouts.
export function createGemmaProjectionCache(device, maxBytes = 8 * 1024 ** 2, maxLayouts = 16) {
    const layouts = new Map(), slots = [];
    let bytes = 0, busy = false, disabled = false;

    function drop(key) {
        const layout = layouts.get(key);
        for (const buffer of layout.buffers) buffer.destroy();
        bytes -= layout.bytes;
        layouts.delete(key);
    }
    function close() {
        disabled = true;
        if (busy) return; // The current lease will finish cleanup.
        for (const key of layouts.keys()) drop(key);
        for (const buffer of slots) buffer?.destroy();
        slots.length = 0;
    }
    function take(plans, batch, mode) {
        if (busy || disabled || !plans.every((p) => p.packed && p.tiles <= 512)) return null;
        // The shape and span uniforms are immutable for this exact geometry.
        // Tensor identity is deliberately absent; the binding check below
        // handles different weights or staging windows in consecutive layers.
        const key = [mode, batch, ...plans.map(({ tensor, rows, tile, gated }) =>
            [tensor.type, tensor.columns, rows, tile, +gated].join(":"))].join("/");
        const layout = layouts.get(key) ?? { buffers: [], groups: new WeakMap(), bytes: 0 };
        layouts.delete(key);
        bytes -= layout.bytes;
        busy = true;
        let next = 0, slot = 0;
        function make(size, usage, data) {
            const index = next++;
            const old = layout.buffers[index];
            if (old) {
                if (old.size !== size || old.usage !== usage) throw new Error("Gemma scratch layout changed.");
                return old;
            }
            while (layouts.size && bytes + layout.bytes + size > maxBytes) drop(layouts.keys().next().value);
            const buffer = device.createBuffer({ size, usage });
            layout.buffers.push(buffer);
            layout.bytes += size;
            if (data) device.queue.writeBuffer(buffer, 0, typeof data === "function" ? data() : data);
            return buffer;
        }
        // The stream lazily requests at most two slots. Only a completed
        // projection can lend them to another stream, even across shapes.
        function stage(size, usage) {
            const index = slot++;
            if (index >= 2) throw new Error("Too many Gemma staging buffers.");
            const old = slots[index];
            if (old?.size >= size && old.usage === usage) return old;
            if (old) {
                old.destroy();
                slots[index] = null;
            }
            slots[index] = device.createBuffer({ size, usage });
            return slots[index];
        }
        // Each offsets buffer belongs to one projection with fixed input,
        // output and shape buffers in this layout. Only the weight can move.
        function bind(pipeline, offsets, tile, weight, create) {
            let groups = layout.groups.get(offsets);
            if (!groups) layout.groups.set(offsets, groups = []);
            const previous = groups[tile];
            const buffer = weight.buffer ?? weight;
            if (previous && previous.pipeline === pipeline && previous.buffer === buffer &&
                previous.offset === weight.offset && previous.size === weight.size) return previous.group;
            const group = create();
            groups[tile] = { pipeline, buffer, offset: weight.offset, size: weight.size, group };
            return group;
        }
        function release(success) {
            busy = false;
            layouts.set(key, layout);
            bytes += layout.bytes;
            if (!success || disabled) return close();
            while (bytes > maxBytes || layouts.size > maxLayouts) drop(layouts.keys().next().value);
        }
        return { make, stage, bind, release };
    }
    return { take, close, get idle() { return !busy && (bytes > 0 || slots.length > 0); } };
}
