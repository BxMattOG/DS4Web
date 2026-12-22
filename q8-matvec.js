import { createVectorDispatch, loadComputeShader, storageLimit } from "./gpu-dispatch.js";
import { decodeHalf } from "./numeric.js";

const tileBudget = 4 * 1024 * 1024;

export function q8RowBytes(columns) {
    if (!Number.isSafeInteger(columns) || columns <= 0 || columns % 32 !== 0) {
        throw new Error("Q8_0 columns must be a positive multiple of 32.");
    }
    return (columns / 32) * 34;
}

export function q8TileRows(columns, limits) {
    const rowBytes = q8RowBytes(columns);
    const bufferBytes = storageLimit(limits);
    const weightBytes = Math.min(bufferBytes, tileBudget);
    if (columns * 4 > bufferBytes || rowBytes > weightBytes) {
        throw new Error("This Q8_0 row exceeds the probe's WebGPU buffer budget.");
    }
    return Math.min(Math.floor(weightBytes / rowBytes), limits.maxComputeWorkgroupsPerDimension);
}

function checkTile(packed, input, rows) {
    if (!(packed instanceof Uint8Array) || !(input instanceof Float32Array)) {
        throw new TypeError("Expected packed Q8_0 bytes and an FP32 input vector.");
    }
    const rowBytes = q8RowBytes(input.length);
    if (!Number.isSafeInteger(rows) || rows <= 0 || packed.byteLength !== rowBytes * rows) {
        throw new Error("Q8_0 data must contain the exact number of complete rows.");
    }
    return rowBytes;
}

// Scalar dot_q8_0_row_f32_ref layout and formula from ds4.c, with a wider accumulator.
export function q8Reference(packed, input, rows) {
    const rowBytes = checkTile(packed, input, rows);
    const view = new DataView(packed.buffer, packed.byteOffset, packed.byteLength);
    const reference = new Float64Array(rows);
    const tolerance = new Float64Array(rows);
    for (let row = 0; row < rows; row++) {
        let sum = 0;
        let magnitude = 0;
        for (let b = 0; b < input.length / 32; b++) {
            const offset = row * rowBytes + b * 34;
            const scale = decodeHalf(view.getUint16(offset, true));
            for (let lane = 0; lane < 32; lane++) {
                const term = scale * view.getInt8(offset + 2 + lane) * input[b * 32 + lane];
                sum += term;
                magnitude += Math.abs(term);
            }
        }
        reference[row] = sum;
        tolerance[row] = 1e-5 + 5e-6 * magnitude;
    }
    return { reference, tolerance };
}

export async function createQ8Matvec(device) {
    const module = await loadComputeShader(device, new URL("q8-matvec.wgsl", import.meta.url));
    const dispatch = await createVectorDispatch(device, module, "matvec");

    return async function matvec(packed, input, rows) {
        checkTile(packed, input, rows);
        if (rows > q8TileRows(input.length, device.limits)) {
            throw new Error("Q8_0 tile exceeds WebGPU limits; dispatch fewer rows.");
        }
        return dispatch(packed, input, new Uint32Array([input.length / 32]), rows, rows);
    };
}
