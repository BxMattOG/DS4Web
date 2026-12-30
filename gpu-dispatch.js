export const wordBytes = (n) => Math.ceil(n / 4) * 4;

export class WebGpuMemoryError extends Error {}

export function createGpuScratchPool(device, maxBytes, maxBuffers = 256) {
    const idle = [];
    let bytes = 0;
    function drop(index, destroy) {
        const [buffer] = idle.splice(index, 1);
        bytes -= buffer.size;
        if (destroy) buffer.destroy();
        return buffer;
    }
    return {
        take(size, usage) {
            const index = idle.findLastIndex((buffer) => buffer.size === size && buffer.usage === usage);
            return index < 0 ? device.createBuffer({ size, usage }) : drop(index, false);
        },
        release(buffer) {
            if (!maxBuffers || buffer.size > maxBytes || buffer.mapState !== "unmapped") {
                buffer.destroy();
                return;
            }
            while (idle.length >= maxBuffers || bytes + buffer.size > maxBytes) drop(0, true);
            idle.push(buffer);
            bytes += buffer.size;
        },
        clear() {
            for (const buffer of idle) buffer.destroy();
            idle.length = 0;
            bytes = 0;
        },
    };
}

export async function withGpuErrors(device, label, run) {
    device.pushErrorScope("out-of-memory");
    device.pushErrorScope("validation");
    try {
        return await run();
    } finally {
        const [validation, memory] = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
        if (memory) throw new WebGpuMemoryError(`WebGPU ${label}: ${memory.message}`);
        if (validation) throw new Error(`WebGPU ${label}: ${validation.message}`);
    }
}

export function storageLimit(limits) {
    return Math.floor(Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize) / 4) * 4;
}

export async function loadComputeShader(device, url) {
    const response = await fetch(url, { cache: "no-cache" });
    if (!response.ok) throw new Error(`Cannot load ${url.pathname} (HTTP ${response.status}).`);
    const module = device.createShaderModule({ label: url.pathname, code: await response.text() });
    const { messages } = await module.getCompilationInfo();
    const errors = messages.filter(({ type }) => type === "error");
    if (errors.length) {
        throw new Error(errors.map(({ lineNum, message }) => `WGSL line ${lineNum}: ${message}`).join("\n"));
    }
    return module;
}

// Cache immutable builds per device, never per chat or weight file. A failed
// fetch or compile leaves other successful builds available for the next turn.
const libraries = new WeakMap();
export function computeShader(device, name) {
    if (!libraries.has(device)) libraries.set(device, new Map());
    const library = libraries.get(device);
    if (library.has(name)) return library.get(name);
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
    const module = () => once(null, () => loadComputeShader(device, new URL(`./${name}.wgsl`, import.meta.url)));
    function pipeline(entryPoint, constants) {
        const key = constants ? JSON.stringify([entryPoint, Object.entries(constants).sort()]) : entryPoint;
        return once(key, async () => device.createComputePipelineAsync({
            label: entryPoint, layout: "auto", compute: { module: await module(), entryPoint, constants },
        }));
    }
    // A dispatch can close over a per-run profiler. Only share its pipeline.
    function lazyVector(entryPoint, constants, beginPass) {
        let dispatch;
        return async () => {
            if (!dispatch) {
                const compiled = await pipeline(entryPoint, constants);
                dispatch ??= bindVectorDispatch(device, compiled, entryPoint, beginPass);
            }
            return dispatch;
        };
    }
    const shader = { module, pipeline, lazyVector };
    library.set(name, shader);
    return shader;
}

export async function uploadStorageInputs(device, arrays) {
    const buffers = [];
    try {
        device.pushErrorScope("out-of-memory");
        device.pushErrorScope("validation");
        try {
            for (const data of arrays) {
                const buffer = device.createBuffer({ size: wordBytes(data.byteLength), usage: GPUBufferUsage.STORAGE,
                    mappedAtCreation: true });
                buffers.push(buffer);
                new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
                buffer.unmap();
            }
        } finally {
            const [validation, memory] = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
            if (memory) throw new WebGpuMemoryError(`WebGPU storage upload: ${memory.message}`);
            if (validation) throw new Error(`WebGPU storage upload: ${validation.message}`);
        }
        return buffers;
    } catch (error) {
        for (const buffer of buffers) buffer.destroy();
        throw error;
    }
}

export async function uploadStorageInput(device, data) {
    return (await uploadStorageInputs(device, [data]))[0];
}

// Keep read-only inputs on the device across a series of tiled dispatches.
export async function withStorageInputs(device, arrays, run) {
    const buffers = await uploadStorageInputs(device, arrays);
    try {
        return await run(...buffers);
    } finally {
        for (const buffer of buffers) buffer.destroy();
    }
}

// This diagnostic path deliberately reads back each operation before releasing its buffers.
export async function createVectorDispatch(device, module, entryPoint, constants, beginPass) {
    const pipeline = await device.createComputePipelineAsync({
        label: entryPoint,
        layout: "auto",
        compute: { module, entryPoint, constants },
    });
    return bindVectorDispatch(device, pipeline, entryPoint, beginPass);
}

function bindVectorDispatch(device, pipeline, entryPoint, beginPass) {
    const layout = pipeline.getBindGroupLayout(0);
    return async (a, b, params, groups, outputLength, extra) => {
        const buffers = [];
        function buffer(size, usage) {
            const result = device.createBuffer({ size, usage });
            buffers.push(result);
            return result;
        }
        function upload(data, usage) {
            const size = wordBytes(data.byteLength);
            const target = buffer(size, usage | GPUBufferUsage.COPY_DST);
            if (size === data.byteLength) {
                device.queue.writeBuffer(target, 0, data);
            } else {
                const padded = new Uint8Array(size);
                padded.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
                device.queue.writeBuffer(target, 0, padded);
            }
            return target;
        }

        device.pushErrorScope("out-of-memory");
        device.pushErrorScope("validation");
        try {
            const bytes = outputLength * 4;
            const output = buffer(bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
            const readback = buffer(bytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
            const storage = GPUBufferUsage.STORAGE;
            const bindStorage = (input) => ArrayBuffer.isView(input) ? upload(input, storage) : input;
            const bindings = [bindStorage(a), bindStorage(b), output, upload(params, GPUBufferUsage.UNIFORM)];
            if (extra) bindings.push(bindStorage(extra));
            const bindGroup = device.createBindGroup({
                layout,
                entries: bindings.map((gpuBuffer, binding) => ({ binding, resource: { buffer: gpuBuffer } })),
            });
            const encoder = device.createCommandEncoder();
            const pass = beginPass?.(encoder) ?? encoder.beginComputePass();
            pass.setPipeline(pipeline);
            pass.setBindGroup(0, bindGroup);
            if (Array.isArray(groups)) pass.dispatchWorkgroups(...groups);
            else pass.dispatchWorkgroups(groups);
            pass.end();
            encoder.copyBufferToBuffer(output, 0, readback, 0, bytes);
            device.queue.submit([encoder.finish()]);
            await readback.mapAsync(GPUMapMode.READ);
            const values = new Float32Array(readback.getMappedRange()).slice();
            readback.unmap();
            return values;
        } finally {
            for (const gpuBuffer of buffers) gpuBuffer.destroy();
            const [validation, memory] = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
            if (memory) throw new WebGpuMemoryError(`WebGPU ${entryPoint}: ${memory.message}`);
            if (validation) throw new Error(`WebGPU ${entryPoint}: ${validation.message}`);
        }
    };
}
