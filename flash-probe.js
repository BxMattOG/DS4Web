import { makeFlashFixture } from "./flash-fixture.js";
import { createFlashKernels, flashRowBytes, MXFP4, Q4_K, Q5_K, Q6_K } from "./flash-kernels.js";
import { createFlashLayerState, decodeFlashHca, flashShape, windowRows } from "./flash-layer.js";
import { loadFlashQ2Layer3 } from "./flash-weights.js";

function compare(label, actual, expected, absolute, relative = 0) {
    const bytes = Uint8Array.from(atob(expected), (c) => c.charCodeAt(0));
    const oracle = new DataView(bytes.buffer);
    if (actual.length * 4 !== bytes.length) throw new Error(`${label}: unexpected length.`);
    let maxError = 0;
    for (let i = 0; i < actual.length; i++) {
        const ref = oracle.getFloat32(i * 4, true);
        const error = Math.abs(actual[i] - ref);
        if (!Number.isFinite(error) || error > absolute + relative * Math.abs(ref)) {
            throw new Error(`${label}[${i}]: browser ${actual[i]}, native ${ref}.`);
        }
        maxError = Math.max(maxError, error);
    }
    return maxError;
}

async function checkRoutedProjections(kernels) {
    // Scalar results from ds4.c's matching quantized dot products.
    const cases = [
        ["Q4_K", Q4_K, 512, [1.44251084, -1.52313447, 1.21035635]],
        ["Q5_K", Q5_K, 512, [8.20673752, 18.3813896, -17.8756218]],
        ["Q6_K", Q6_K, 512, [-111.50399, -55.2477112, 68.7486496]],
        ["MXFP4", MXFP4, 96, [0.0226762462, 0.021592034, -0.273375958]],
    ];
    const reports = [];
    for (const [name, type, columns, expected] of cases) {
        const rows = expected.length;
        const stride = flashRowBytes(type, columns);
        const x = Float32Array.from({ length: columns }, (_, i) => ((i * 37 % 131) - 65) / 127);
        const data = new Uint8Array(rows * stride);
        const view = new DataView(data.buffer);
        for (let row = 0; row < rows; row++) {
            const start = row * stride;
            for (let j = 0; j < stride; j++) data[start + j] = (j * 83 + row * 19 + 7) & 255;
            if (type === Q4_K || type === Q5_K) {
                view.setUint16(start, 0x1800, true);
                view.setUint16(start + 2, 0x1400, true);
                view.setUint16(start + stride / 2, 0x2000, true);
                view.setUint16(start + stride / 2 + 2, 0x1800, true);
            } else if (type === Q6_K) {
                view.setUint16(start + 208, 0x1800, true);
                view.setUint16(start + stride / 2 + 208, 0x2000, true);
            } else {
                for (let b = 0; b < 3; b++) data[start + b * 17] = 118 + b + row;
            }
        }
        const readRows = (start, n) => data.subarray(start * stride, (start + n) * stride);
        const values = await kernels.matvec({ type, columns, rows, readRows }, x);
        const error = Math.max(...values.map((v, i) => Math.abs(v - expected[i])));
        if (!Number.isFinite(error) || values.some((v, i) => Math.abs(v - expected[i]) > 2e-6 + 6e-7 * Math.abs(expected[i]))) {
            throw new Error(`${name} projection differs from native DS4 (max error ${error}).`);
        }
        reports.push(`${name} projection matched DS4's scalar reference (max error ${error.toExponential(2)}).`);
    }
    return reports;
}

export async function runFlashProbe(device, file) {
    const kernels = await createFlashKernels(device);
    if (file) {
        const weights = await loadFlashQ2Layer3(file);
        const input = Float32Array.from({ length: flashShape.embedding * 4 }, (_, i) => ((i * 53 % 251) - 125) / 251);
        const { output, selected } = await decodeFlashHca(kernels, weights, createFlashLayerState(), input);
        return [
            `Block 3 returned ${output.length} residual values at position 0.`,
            `Routed experts: ${selected.map(({ id }) => id).join(", ")}.`,
            "Synthetic residual input; this run does not compare with native DS4 or generate tokens.",
        ];
    }

    const { file: fixture, shape, state, inputs } = makeFlashFixture();
    const response = await fetch(new URL("flash-reference.json", import.meta.url));
    if (!response.ok) throw new Error(`Cannot load the native layer fixture (HTTP ${response.status}).`);
    const { steps } = await response.json();
    const weights = await loadFlashQ2Layer3(fixture, shape);
    const firstRows = state.raw.slice(0, 2);
    const reports = [];
    for (const [i, input] of inputs.entries()) {
        const { output, selected } = await decodeFlashHca(kernels, weights, state, input, shape);
        const reference = steps[i];
        const position = state.position - 1;
        if (selected.length !== reference.selected.length ||
            selected.some(({ id }, j) => id !== reference.selected[j])) {
            throw new Error(`Position ${position}: routed expert IDs differ from native DS4.`);
        }
        if (state.position !== windowRows + i || state.raw.length !== windowRows || state.compressed.length !== 1 ||
            state.pendingKV.length !== i || state.pendingScores.length !== i ||
            state.raw[0].some((value, j) => value !== firstRows[i][j])) {
            throw new Error(`Position ${position}: unexpected HCA cache state.`);
        }
        compare("Expert weights", selected.map(({ weight }) => weight), reference.weights, 2e-6);
        const rawError = compare("Raw KV", state.raw.at(-1), reference.raw, 2e-6, 1e-3);
        const compError = compare("Compressed KV", state.compressed[0], reference.compressed, 2e-6, 1e-3);
        const error = compare("Layer output", output, reference.output, 1e-4);
        reports.push(`Position ${position}: ${output.length} residuals, max absolute error ${error.toExponential(2)}; ` +
            `KV max error ${Math.max(rawError, compError).toExponential(2)}; all six experts matched.`);
    }
    return [...reports, ...await checkRoutedProjections(kernels)];
}
