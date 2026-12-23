import { loadComputeShader, WebGpuMemoryError } from "./gpu-dispatch.js";

// One GPUDevice has one fixed feature set. Share in-flight builds as well as
// completed ones, but let a later turn retry a failed fetch or compilation.
const devices = new WeakMap();
export function gemmaShaders(device) {
    if (devices.has(device)) return devices.get(device);
    const builds = new Map();
    function once(key, build) {
        if (!builds.has(key)) {
            const promise = build().catch((error) => {
                builds.delete(key);
                throw error;
            });
            builds.set(key, promise);
        }
        return builds.get(key);
    }
    const module = (name) => once(name, () =>
        loadComputeShader(device, new URL(`./gemma4-${name}.wgsl`, import.meta.url)));
    function pipeline(name, entryPoint, constants) {
        const key = constants ? JSON.stringify([name, entryPoint, Object.entries(constants).sort()])
            : `${name}:${entryPoint}`;
        return once(key, async () => device.createComputePipelineAsync({
            layout: "auto", compute: { module: await module(name), entryPoint, constants },
        }));
    }
    const shaders = { module, pipeline };
    devices.set(device, shaders);
    return shaders;
}

// Immutable buffers belong to the loaded kernels, never to a particular
// reply. Do not evict an entry while a resident decoder may still bind it.
export const gemmaParameterBudget = 4 * 1024 ** 2;
export function createGemmaParameters(device, weights, budget = gemmaParameterBudget) {
    budget = Math.min(budget, gemmaParameterBudget);
    const buffers = new Set(), uniforms = new Map();
    let storage = new WeakMap();
    let bytes = 0, hits = 0, reusedBytes = 0, disabled = false;
    let limit = weights?.stats().gpuLimit ?? 0;
    function clear(error) {
        if (error instanceof WebGpuMemoryError) disabled = true;
        for (const buffer of buffers) buffer.destroy();
        buffers.clear();
        uniforms.clear();
        storage = new WeakMap();
        bytes = 0;
    }
    function checkBudget() {
        const next = weights?.stats().gpuLimit ?? 0;
        if (next < limit) clear();
        limit = next;
    }
    function bind(temporary) {
        const { STORAGE, UNIFORM, COPY_DST } = GPUBufferUsage;
        function get(map, key, usage, create) {
            if (!limit || disabled || key == null) return temporary(create(), usage);
            const existing = map.get(key);
            if (existing) {
                hits++;
                reusedBytes += existing.size;
                return existing;
            }
            const data = create();
            if (data.byteLength > budget - bytes || buffers.size >= 1024) return temporary(data, usage);
            const buffer = device.createBuffer({ size: data.byteLength, usage: usage | COPY_DST });
            buffers.add(buffer);
            bytes += data.byteLength;
            device.queue.writeBuffer(buffer, 0, data);
            map.set(key, buffer);
            return buffer;
        }
        return {
            // Loaded F32 norm vectors have stable identity in bindWeights.
            vector: (data) => get(storage, data, STORAGE, () => data),
            qk: (layer, q, k) => get(storage, layer, STORAGE, () => {
                const scales = new Float32Array(q.length + k.length);
                scales.set(q);
                scales.set(k, q.length);
                return scales;
            }),
            mask: (model) => get(storage, model, STORAGE, () => {
                const data = new Uint32Array(Math.ceil(model.shape.vocab / 32));
                for (const id of model.suppressed) data[id >>> 5] |= 1 << (id & 31);
                return data;
            }),
            // Share vec4 uniforms by their exact words, including float bits.
            uniform(data) {
                const words = new Uint32Array(data.buffer, data.byteOffset, data.byteLength / 4);
                return get(uniforms, `words:${words.join()}`, UNIFORM, () => data);
            },
            table: (key, create) => get(uniforms, key, UNIFORM, create),
        };
    }
    return { bind, checkBudget, clear, stats: () => ({ bytes, hits, reusedBytes, disabled }) };
}
