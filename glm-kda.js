import { createVectorDispatch, loadComputeShader, storageLimit } from "./gpu-dispatch.js";

export async function createGlmKda(device, signal) {
    const module = await loadComputeShader(device, new URL("./glm-kda.wgsl", import.meta.url));
    const dispatch = await createVectorDispatch(device, module, "step");
    return function createState(heads, width, epsilon) {
        const projection = heads * width;
        const size = 4 * projection * (width + 9);
        if (width < 1 || width > 128 || heads > device.limits.maxComputeWorkgroupsPerDimension ||
            size > storageLimit(device.limits)) throw new Error("GLM KDA state exceeds WebGPU limits.");
        const state = device.createBuffer({ label: "GLM KDA state", size, usage: GPUBufferUsage.STORAGE });
        const params = new Uint32Array([heads, width, 0, 0]);
        new Float32Array(params.buffer).set([-5, epsilon], 2);
        return async (xs, weights) => {
            signal?.throwIfAborted();
            const packed = new Float32Array(5 * projection + heads);
            for (const [i, x] of xs.entries()) packed.set(x, i * projection);
            const out = await dispatch(packed, weights, params, heads, projection, state);
            if (out.some((x) => !Number.isFinite(x))) throw new Error("Nonfinite GLM KDA state output.");
            return out;
        };
    };
}

export async function checkGlmKda(createState) {
    const heads = 2, width = 128, projection = heads * width, epsilon = 1e-5;
    const weights = new Float32Array(13 * projection + heads + width);
    for (let i = 0; i < 3 * projection; i++) {
        weights[4 * i + 2] = 0.5;
        weights[4 * i + 3] = 1;
    }
    weights.fill(1, 13 * projection + heads);
    const ones = new Float32Array(projection).fill(1);
    const zeros = new Float32Array(projection);
    const state = createState(heads, width, epsilon);
    const args = [ones, ones, ones, zeros, zeros, new Float32Array(heads)];
    const v1 = 1 / (1 + Math.exp(-1)), v2 = 1.5 / (1 + Math.exp(-1.5));
    const raw = [0.5 * v1, 0.5 * v2 + 0.25 * Math.exp(-2.5) * v1].map((v) => v / Math.sqrt(width));
    let error = 0;
    for (const value of raw) {
        const expected = 0.5 * value / Math.sqrt(value * value + epsilon);
        for (const actual of await state(args, weights)) error = Math.max(error, Math.abs(actual - expected));
    }
    if (!Number.isFinite(error) || error > 2e-5) {
        throw new Error(`GLM KDA differs from the two-step scalar reference by ${error}.`);
    }
    return `KDA recurrence matched the scalar reference (max error ${error.toExponential(2)}).`;
}
