import { createVectorDispatch, loadComputeShader, storageLimit } from "./gpu-dispatch.js";

export async function createMistralGdp(device, signal) {
    const module = await loadComputeShader(device, new URL("./mistral-gdp.wgsl", import.meta.url));
    const dispatch = await createVectorDispatch(device, module, "gdp_step");
    return function createGdpState({ qkHeads, qkWidth, valueHeads, valueHeadWidth, householder, cyclicHeads = false }) {
        const qDim = qkHeads * qkWidth;
        const vDim = valueHeads * valueHeadWidth;
        const bytes = 4 * vDim * qkWidth;
        if (bytes > storageLimit(device.limits) || valueHeads > device.limits.maxComputeWorkgroupsPerDimension) {
            throw new Error("Mistral 5 recurrent state exceeds WebGPU limits.");
        }
        const transfers = GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const state = device.createBuffer({ label: "Delta recurrence state", size: bytes, usage: GPUBufferUsage.STORAGE | transfers });
        const params = new Uint32Array([
            qkWidth, valueHeadWidth, householder, valueHeads / qkHeads,
            qDim, valueHeads, cyclicHeads ? qkHeads : 0, 0,
        ]);
        let saved;
        async function transfer(restore) {
            signal?.throwIfAborted();
            if (restore && !saved) throw new Error("Missing WebGPU recurrence checkpoint.");
            device.pushErrorScope("out-of-memory");
            device.pushErrorScope("validation");
            try {
                saved ??= device.createBuffer({ label: "Delta recurrence checkpoint", size: bytes, usage: transfers });
                const cmd = device.createCommandEncoder();
                cmd.copyBufferToBuffer(restore ? saved : state, 0, restore ? state : saved, 0, bytes);
                device.queue.submit([cmd.finish()]);
            } finally {
                const [validation, memory] = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
                if (validation || memory) throw new Error(`WebGPU recurrence checkpoint: ${(validation ?? memory).message}`);
            }
        }
        const step = async (query, keys, values, decay, beta) => {
            signal?.throwIfAborted();
            const activations = new Float32Array(query.length + keys.length + values.length);
            activations.set(query);
            activations.set(keys, query.length);
            activations.set(values, query.length + keys.length);
            const scales = new Float32Array(decay.length + beta.length);
            scales.set(decay);
            scales.set(beta, decay.length);
            const out = await dispatch(activations, scales, params, valueHeads, vDim, state);
            if (out.some((x) => !Number.isFinite(x))) throw new Error("Nonfinite delta recurrence output.");
            return out;
        };
        step.save = () => transfer(false);
        step.restore = () => transfer(true);
        return step;
    };
}

export async function checkMistralGdp(createState) {
    const step = createState({ qkHeads: 1, qkWidth: 1, valueHeads: 2, valueHeadWidth: 1, householder: 2 });
    const args = [[1], [1, 1], [2, 5, 4, 3], [0.5, 0.25], [0.5, 1, 0.5, 0.5]].map((xs) => Float32Array.from(xs));
    const first = await step(...args), next = await step(...args);
    if (first[0] !== 5 || first[1] !== 2.5 || next[0] !== 5 || next[1] !== 2.65625) {
        throw new Error("Mistral GDP disagrees with the two-step scalar reference.");
    }
    return "GDP matched the two-step scalar reference.";
}
