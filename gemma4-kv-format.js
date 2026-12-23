import { decodeHalf, encodeHalf } from "./numeric.js";

// Strides count logical components. Compact pages contain IEEE binary16
// words in K-then-V order, identical in host memory, storage and WGSL.
export function gemmaKvRowBytes({ stride, half }) {
    return stride * (half ? 2 : 4);
}

export function gemmaKvView(buffer, offset, bytes, half) {
    const data = half ? new Uint16Array(buffer, offset, bytes / 2) : new Float32Array(buffer, offset, bytes / 4);
    if (half) validateHalf(data);
    else for (let i = 0; i < data.length; i++) {
        if (!Number.isFinite(data[i])) throw new Error("Nonfinite Gemma KV data.");
    }
    return data;
}

export function expandHalf(values) {
    if (typeof Float16Array === "undefined") return Float32Array.from(values, decodeHalf);
    return new Float32Array(new Float16Array(values.buffer, values.byteOffset, values.length));
}

function validateHalf(bits) {
    for (let i = 0; i < bits.length; i++) {
        if ((bits[i] & 0x7c00) === 0x7c00) throw new Error("Nonfinite Gemma FP16 KV data.");
    }
}

export function storeHalf(page, at, values) {
    if (values instanceof Uint16Array) {
        // Already checked at the GPU readback or checkpoint boundary.
        page.set(values, at);
        return;
    }
    const bits = page.subarray(at, at + values.length);
    if (typeof Float16Array !== "undefined") new Float16Array(bits.buffer, bits.byteOffset, bits.length).set(values);
    else for (let i = 0; i < values.length; i++) bits[i] = encodeHalf(values[i]);
    validateHalf(bits);
}
