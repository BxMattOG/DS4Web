import { BF16, F16, F32, flashRowBytes, I32, Q4_0, Q4_K, Q8_0 } from "./flash-kernels.js";
import { decodeHalf } from "./numeric.js";

export function weightLayout(id, name, type, dims, optional = false, alternatives = []) {
    return { id, name, type, dims, stride: flashRowBytes(type, dims[0]), optional,
        otherStrides: new Map(alternatives
            .filter((t) => t !== Q4_K || dims[0] % 256 === 0)
            .map((t) => [t, flashRowBytes(t, dims[0])])) };
}

export function decodeDense(type, bytes, columns) {
    const data = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const values = new Float32Array(columns);
    if (type === Q8_0 || type === Q4_0) {
        const block = type === Q8_0 ? 34 : 18;
        for (let i = 0; i < columns; i += 32) {
            const offset = i / 32 * block;
            const scale = decodeHalf(data.getUint16(offset, true));
            for (let j = 0; j < 32; j++) {
                const value = type === Q8_0 ? data.getInt8(offset + 2 + j) :
                    ((bytes[offset + 2 + (j & 15)] >> ((j >> 4) * 4)) & 15) - 8;
                values[i + j] = scale * value;
            }
        }
    } else if (type === Q4_K) {
        for (let b = 0; b < columns / 256; b++) {
            const block = b * 144;
            const d = decodeHalf(data.getUint16(block, true));
            const dmin = decodeHalf(data.getUint16(block + 2, true));
            const s = bytes.subarray(block + 4, block + 16);
            for (let g = 0; g < 8; g++) {
                const scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
                const min = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
                for (let j = 0; j < 32; j++) {
                    const q = (bytes[block + 16 + (g >> 1) * 32 + j] >> ((g & 1) * 4)) & 15;
                    values[b * 256 + g * 32 + j] = d * scale * q - dmin * min;
                }
            }
        }
    } else if (type === F16) {
        for (let i = 0; i < columns; i++) values[i] = decodeHalf(data.getUint16(i * 2, true));
    } else if (type === BF16) {
        const bits = new Uint32Array(values.buffer);
        for (let i = 0; i < columns; i++) bits[i] = data.getUint16(i * 2, true) << 16;
    } else if (type === F32) {
        for (let i = 0; i < columns; i++) values[i] = data.getFloat32(i * 4, true);
    } else {
        throw new Error(`Cannot read tensor vector of type ${type}.`);
    }
    return values;
}

export function bindWeights(all, layouts, label) {
    const byId = new Map(layouts.map(({ id, name }) => [id, all.get(name)]));
    const vectors = new Map();
    function tensor(name) {
        const tensor = byId.get(name);
        if (!tensor) throw new Error(`Missing ${label} tensor ${name}.`);
        return tensor;
    }
    function validate(data, name) {
        if (data.some((value) => !Number.isFinite(value))) {
            throw new Error(`Nonfinite values in ${label} tensor ${name}.`);
        }
        return data;
    }
    return {
        tensor,
        async vector(name, row = 0) {
            if (name === "exp_probs_b" && !byId.get(name)) return null;
            const t = tensor(name);
            const cacheKey = t.rows <= 4 && t.type === F32 ? `${name}:${row}` : null;
            if (cacheKey && vectors.has(cacheKey)) return vectors.get(cacheKey);
            const data = await t.readRows(row, 1);
            if (t.type === I32) {
                const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
                return Int32Array.from({ length: t.columns }, (_, i) => view.getInt32(i * 4, true));
            }
            const values = validate(decodeDense(t.type, data, t.columns), name);
            if (cacheKey) vectors.set(cacheKey, values);
            return values;
        },
        async plainTable(name) {
            const t = tensor(name);
            if (![F32, F16, BF16].includes(t.type) || t.rows * t.columns > 65536) {
                throw new Error(`Expected a small float table for ${label} tensor ${name}.`);
            }
            if (!vectors.has(name)) {
                const data = await t.readRows(0, t.rows);
                vectors.set(name, validate(decodeDense(t.type, data, t.rows * t.columns), name));
            }
            return vectors.get(name);
        },
    };
}
