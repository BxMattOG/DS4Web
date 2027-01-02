import { createGemmaQueryTile } from "./gemma4-attention.js";
import { gemmaKvRowBytes, gemmaKvView } from "./gemma4-kv-format.js";
import { createGemmaRotationBuffers } from "./gemma4-rope.js";
import { createGemmaParameters, gemmaShaders } from "./gemma4-setup.js";
import { createGemmaProjectionCache } from "./gemma4-projection-cache.js";
import { createGemmaWeightStream } from "./gemma4-stream.js";
import { bindGemmaPrefillKv, createGemmaPrefillKv, gemmaMinFusedRows, gemmaPrefillSlabLimit, gemmaTextBatch } from "./gemma4-prefill.js";
import { computeShader, createGpuScratchPool, storageLimit, WebGpuMemoryError, withGpuErrors, withStorageInputs } from "./gpu-dispatch.js";
import { roundEven } from "./numeric.js";
import { q8RowBytes } from "./q8-matvec.js";
import { weightUploadWindow, withWeightTile } from "./weight-cache.js";

export const F32 = 0;
export const F16 = 1;
export const Q4_0 = 2;
export const Q4_1 = 3;
export const Q8_0 = 8;
export const Q2_K = 10;
export const Q4_K = 12;
export const Q5_K = 13;
export const Q6_K = 14;
export const IQ2_XXS = 16;
export const I8 = 24;
export const I32 = 26;
export const BF16 = 30;
export const MXFP4 = 39;

// GGML's IQ2_XXS grid (see THIRD_PARTY_NOTICES.md), as two-bit indices into [8, 25, 43].
const gridBytes = atob(
    "AAACAAUACAAKABEAFAAgACIAKAAqAEEARABQAFgAYQBkAIAAggCKAKIAAQEEARABFQFAAYQBmAEA" +
    "AgICIgKCAgEEBAQQBCEEJARABEIESARgBIEEhASQBKQEAAUCBQgFIAVGBWkFgAWRBQkGEAZABoQG" +
    "pAYACAUICAgUCCgIQQhECFAIUgiICAQJQAkCChQKARAEEBAQIRBAEGAQhBCQEJUQABEIESARUBFa" +
    "EYARJBJFEgAUCBQgFCUUSRSAFBgVYhUAFhYWARgEGBAYQBiBGAAZBRmgGVEaACACIAogRCBhIIAg" +
    "giApIUghACICIgEkBCQQJEAkViQAJUElZCWQJggoICiUKEQqAUAEQBBAGEAhQCRAQEBIQFZAYECB" +
    "QIRAkEAAQSBBYUGAQYVBAUIQQkhCVkJoQgBECEQgRIBEmUQSRSRFAEYBSARIEEhASEVIAElYSWFJ" +
    "gklFSpBKAFAIUBFQGVAgUIBQiFAEUUJRpFGRUpBUklQKVQFWVFYAWBFYGVhkWEBZCFoEYBBgQGBo" +
    "YABhVWEYYmBiAGQFZBBlEmWEZUJoAIACgAqAQYCCgASBGIFAgRGCAYQEhBCEFYRAhGCEAIVGhZSF" +
    "CYZAhmCGAogEiRGKBJAQkCSQQJChkBaRgJFFkgCUIpRElFGVgZggmQKgUKCFoAmhAKIYpFCoBKk=");
export const iq2Grid = Uint32Array.from({ length: 256 }, (_, i) =>
    gridBytes.charCodeAt(2 * i) | (gridBytes.charCodeAt(2 * i + 1) << 8));

export function flashRowBytes(type, columns) {
    if (!Number.isSafeInteger(columns) || columns <= 0) throw new RangeError("Invalid tensor width.");
    if (type === F32 || type === I32) return columns * 4;
    if (type === I8) return columns;
    if (type === F16 || type === BF16) return columns * 2;
    if (type === Q8_0) return q8RowBytes(columns);
    if (type === MXFP4 && columns % 32 === 0) return columns / 32 * 17;
    if (type === Q4_0 && columns % 32 === 0) return columns / 32 * 18;
    if (type === Q4_1 && columns % 32 === 0) return columns / 32 * 20;
    if (columns % 256 === 0) {
        if (type === IQ2_XXS) return columns / 256 * 66;
        if (type === Q2_K) return columns / 256 * 84;
        if (type === Q4_K) return columns / 256 * 144;
        if (type === Q5_K) return columns / 256 * 176;
        if (type === Q6_K) return columns / 256 * 210;
    }
    throw new Error(`Unsupported tensor type or block width: type ${type}, ${columns} columns.`);
}

export function quantizedInput(input, useK) {
    const width = useK ? 256 : 32;
    if (!input.length || input.length % width) throw new Error(`Expected ${width}-aligned activations.`);
    const values = new Int32Array(input.length + input.length / width);
    const scales = new Float32Array(values.buffer, input.length * 4);
    for (let offset = 0; offset < input.length; offset += width) {
        let extreme = 0;
        for (let i = offset; i < offset + width; i++) {
            if (!Number.isFinite(input[i])) throw new Error("Nonfinite projection activation.");
            if (Math.abs(input[i]) > Math.abs(extreme)) extreme = input[i];
        }
        if (extreme === 0) continue;
        const scale = useK ? 0 : Math.fround(Math.abs(extreme) / 127);
        const multiplier = useK ? Math.fround(-127 / extreme) : scale === 0 ? 0 : Math.fround(1 / scale);
        scales[offset / width] = useK ? Math.fround(1 / multiplier) : scale;
        for (let i = offset; i < offset + width; i++) {
            values[i] = Math.max(-128, Math.min(127, roundEven(Math.fround(multiplier * input[i]))));
        }
    }
    return values;
}

async function createMistralFfn(device, shader, signal, weightCache) {
    const loadSum = shader.lazyVector("expert_sum");
    const [project, sum] = await Promise.all([shader.pipeline("expert_project"), loadSum()]);
    const layout = project.getBindGroupLayout(0);
    const limit = storageLimit(device.limits), groups = device.limits.maxComputeWorkgroupsPerDimension;
    const allowed = [F32, F16, BF16, Q8_0, IQ2_XXS, Q2_K, Q4_K, MXFP4];

    return async (up, down, inputs, clamp, routes) => {
        const hidden = down.columns, experts = up.rows / hidden, width = down.rows / experts;
        const rows = inputs.length, selected = routes?.[0]?.length ?? 1, jobs = rows * selected;
        if (!Number.isInteger(experts) || experts < 1 || !Number.isInteger(width) || width < 1 ||
            !rows || rows > groups || !selected || !Number.isFinite(clamp) || clamp < 0 ||
            (!routes && experts !== 1) || (routes && routes.length !== rows) ||
            inputs.some((x) => !(x instanceof Float32Array) || x.length !== up.columns) ||
            !allowed.includes(up.type) || !allowed.includes(down.type) ||
            jobs * Math.max(up.columns, hidden, width, 2) * 4 > limit || Math.ceil(rows * width / 64) > groups) {
            throw new Error("Unsupported Mistral feed-forward shape or WebGPU work size.");
        }

        const byExpert = new Map(), blend = new Uint32Array(jobs * 2), scales = new Float32Array(blend.buffer);
        for (let row = 0; row < rows; row++) {
            const route = routes ? routes[row] : [{ id: 0, weight: 1 }];
            if (route.length !== selected) throw new Error("Inconsistent Mistral expert selection width.");
            for (const [slot, { id, weight }] of route.entries()) {
                if (!Number.isInteger(id) || id < 0 || id >= experts || !Number.isFinite(weight)) {
                    throw new Error("Invalid Mistral expert selection.");
                }
                if (!byExpert.has(id)) byExpert.set(id, []);
                byExpert.get(id).push({ row, slot, weight });
            }
        }
        const activations = new Float32Array(jobs * up.columns), batches = [];
        let next = 0;
        for (const [id, uses] of byExpert) {
            batches.push({ id, first: next, count: uses.length });
            for (const { row, slot, weight } of uses) {
                const at = (row * selected + slot) * 2;
                blend[at] = next;
                scales[at + 1] = weight;
                activations.set(inputs[row], next++ * up.columns);
            }
        }
        const shape = new Uint32Array(4), span = new Uint32Array(4);
        const activation = new Float32Array(span.buffer);
        async function forward() {
            const scratch = [];
            try {
                return await withGpuErrors(device, "Mistral feed-forward", async () => {
                    const make = (size, usage) => {
                        const buffer = device.createBuffer({ size, usage });
                        scratch.push(buffer);
                        return buffer;
                    };
                    const mid = make(jobs * hidden * 4, GPUBufferUsage.STORAGE);
                    const contributions = make(jobs * width * 4, GPUBufferUsage.STORAGE);
                    const params = make(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
                    const offsets = make(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
                    return withStorageInputs(device, [activations, iq2Grid, blend], async (input, grid, route) => {
                        let queuedBytes = 0;
                        async function tiles(tensor, from, to, widthOut, batch, limitValue) {
                            const stride = flashRowBytes(tensor.type, tensor.columns);
                            const tile = Math.min(groups, Math.floor(Math.min(limit, 4 * 1024 * 1024) / stride));
                            if (tile < 1) throw new Error("Mistral expert tile exceeds WebGPU limits.");
                            shape.set([tensor.columns, stride, tensor.type, 3]);
                            span.set([batch.first, 0, widthOut, 0]);
                            activation[3] = limitValue;
                            for (let row = 0; row < widthOut; row += tile) {
                                signal?.throwIfAborted();
                                const n = Math.min(tile, widthOut - row), size = n * stride;
                                span[1] = row;
                                const submit = (weights) => {
                                    device.queue.writeBuffer(params, 0, shape);
                                    device.queue.writeBuffer(offsets, 0, span);
                                    const bind = device.createBindGroup({ layout,
                                        entries: [weights, from, to, params, grid, offsets].map((buffer, binding) =>
                                            ({ binding, resource: { buffer } })) });
                                    const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
                                    pass.setPipeline(project);
                                    pass.setBindGroup(0, bind);
                                    pass.dispatchWorkgroups(n, batch.count);
                                    pass.end();
                                    device.queue.submit([encoder.finish()]);
                                };
                                await withWeightTile(weightCache, tensor, batch.id * widthOut + row, n, size, signal,
                                    (packed) => ArrayBuffer.isView(packed) ? withStorageInputs(device, [packed], submit) : submit(packed));
                                queuedBytes += size;
                                // Keep the amount of in-flight weight streaming bounded without mapping an expert's output.
                                if (queuedBytes >= 32 * 1024 * 1024) {
                                    await device.queue.onSubmittedWorkDone();
                                    queuedBytes = 0;
                                }
                            }
                        }
                        for (const batch of batches) {
                            await tiles(up, input, mid, hidden, batch, clamp);
                            await tiles(down, mid, contributions, width, batch, -1);
                        }
                        signal?.throwIfAborted();
                        const output = await sum(contributions, route, Uint32Array.of(width, selected, rows, 0),
                            Math.ceil(rows * width / 64), rows * width);
                        if (output.some((x) => !Number.isFinite(x))) throw new Error("Nonfinite Mistral feed-forward result.");
                        return Array.from({ length: rows }, (_, i) => output.subarray(i * width, (i + 1) * width));
                    });
                });
            } finally {
                for (const buffer of scratch) buffer.destroy();
            }
        }
        try {
            return await forward();
        } catch (error) {
            if (!(error instanceof WebGpuMemoryError) || !weightCache?.releaseGpu()) throw error;
            signal?.throwIfAborted();
            await device.queue.onSubmittedWorkDone();
            return forward();
        }
    };
}

const isPacked = (type) => type === Q4_0 || type === Q8_0;

// Every Gemma turn scores one row, even on an exact prompt cache hit. Let
// that build overlap model preparation without guessing a prefill variant.
export function prepareGemmaHead(device, model) {
    const tensor = model.head.tensor(model.tied ? "token_embd" : "output");
    return isPacked(tensor.type) ? gemmaShaders(device).pipeline("packed", "gemma_packed_decode")
        : computeShader(device, "flash-kernels").pipeline("expert_project");
}

export async function createFlashKernels(device, signal, weightCache, { gemmaTileLimit = Infinity, gemmaBenchmark } = {}) {
    const flash = computeShader(device, "flash-kernels");
    const loadProject = flash.lazyVector("project");
    const loadAttend = flash.lazyVector("attend");
    const loadIndexScores = flash.lazyVector("index_scores");
    const storageBytes = storageLimit(device.limits);
    const workgroups = device.limits.maxComputeWorkgroupsPerDimension;
    async function matvecBatch(tensor, inputs, start = 0, count = tensor.rows, { floatQ8 = false, floatK = false } = {}) {
        const { type, columns, rows } = tensor;
        if (type === I8 || type === I32 || type === Q4_1 || inputs.length < 1 || inputs.length > workgroups ||
            inputs.some((input) => !(input instanceof Float32Array) || input.length !== columns) ||
            !Number.isSafeInteger(start) || !Number.isSafeInteger(count) || start < 0 || count <= 0 || count > rows - start) {
            throw new Error("Invalid projection layout or row range.");
        }
        const stride = flashRowBytes(type, columns);
        const floatInput = type === F32 || type === F16 || type === BF16 || type === MXFP4 ||
            type === Q4_0 || (type === Q8_0 && floatQ8) ||
            (floatK && (type === Q2_K || type === IQ2_XXS || type === Q4_K));
        const vectors = floatInput ? inputs : inputs.map((input) => quantizedInput(input, type !== Q8_0));
        const batch = vectors.length, size = vectors[0].length;
        const tile = Math.min(workgroups, Math.floor(Math.min(storageBytes, 4 * 1024 * 1024) / stride),
            Math.floor(storageBytes / (4 * batch)));
        if (tile < 1 || batch * size * 4 > storageBytes) throw new Error("Projection exceeds WebGPU limits.");
        let act = vectors[0];
        if (batch > 1) {
            act = new Uint32Array(batch * size);
            for (const [i, v] of vectors.entries()) act.set(new Uint32Array(v.buffer, v.byteOffset, size), i * size);
        }
        const params = new Uint32Array([columns, stride, type, Number(floatQ8) | (Number(floatK) << 1)]);
        signal?.throwIfAborted();
        const project = await loadProject();
        const out = Array.from({ length: batch }, () => new Float32Array(count));
        for (let base = 0; base < count; base += tile) {
            signal?.throwIfAborted();
            const n = Math.min(tile, count - base);
            const values = await withWeightTile(weightCache, tensor, start + base, n, n * stride, signal,
                (packed) => project(packed, act, params, [n, batch], n * batch, iq2Grid));
            if (values.some((value) => !Number.isFinite(value))) {
                throw new Error(`Nonfinite projection result (GGML type ${type}, row ${start + base}).`);
            }
            for (let i = 0; i < batch; i++) out[i].set(values.subarray(i * n, (i + 1) * n), base);
        }
        return out;
    }
    let mistralFfn, gemmaProjection;
    const { pipeline } = gemmaShaders(device);
    const parameters = createGemmaParameters(device, weightCache);
    const gemmaTileBytes = (weightCache?.stats().gpuLimit ?? 0) >= 4 * 1024 ** 3 ? 16 * 1024 ** 2 : 4 * 1024 ** 2;
    // Keep the shared-memory tile on the adapters already using it.
    const wideGroups = device.limits.maxComputeInvocationsPerWorkgroup >= 128 && device.limits.maxComputeWorkgroupSizeX >= 128;
    const wideText = wideGroups && storageBytes >= 16 * 1024 ** 2 && workgroups >= 12288;
    const tiledPrefill = wideGroups && device.features.has("subgroups") && device.limits.maxComputeWorkgroupStorageSize >= 16 * 1024;
    const packedFfn = !tiledPrefill && device.adapterInfo?.vendor === "intel" && device.adapterInfo.architecture === "xe-lpg";
    const prefillScratch = weightCache ? createGpuScratchPool(device, 96 * 1024 ** 2) : null;
    if (gemmaBenchmark) gemmaBenchmark.paths = { tiledPrefill, packedFfn, gemmaTileBytes };
    const gemmaPipelines = {
        benchmark: gemmaBenchmark,
        prefillScratch,
        rotations: prefillScratch && createGemmaRotationBuffers(device, prefillScratch),
        // Use the same tile keys before and after any cache pressure adjustment.
        tileRows: (stride) => Math.min(workgroups, Math.floor(Math.min(storageBytes, gemmaTileBytes, gemmaTileLimit) / stride)),
        parameters,
        packed: () => pipeline("packed", "gemma_packed"),
        packedEight: () => pipeline("packed", "gemma_packed_eight"),
        ffnPairs: () => pipeline("packed", "gemma_ffn_pairs"),
        packedDecode: () => pipeline("packed", "gemma_packed_decode"),
        packedPrefill: tiledPrefill ? (compact) => pipeline("packed", "gemma_packed_prefill",
            compact ? { compact_prefill_tail: true } : undefined) : null,
        packedGateUp: packedFfn ? () => pipeline("packed", "gemma_prefill_gate_up_q4") : null,
        gelu: () => pipeline("packed", "gemma_geglu"),
        generic: () => flash.pipeline("expert_project"),
    };
    if (gemmaBenchmark) gemmaBenchmark.tileRows = gemmaPipelines.tileRows;
    let prefillWeightLimit;
    function checkGemmaWeightCache() {
        const stats = weightCache?.stats();
        // A shrinking weight budget signals pressure even before an allocation fails.
        if (gemmaPipelines.prefillKv && stats.gpuLimit < prefillWeightLimit) {
            gemmaPipelines.prefillKv.release();
            prefillWeightLimit = 0;
        }
        return Boolean(stats?.gpuBytes);
    }
    function releaseGemmaHandoff() {
        const stats = gemmaPipelines.prefillKv?.release();
        gemmaPipelines.prefillKv = null;
        return stats;
    }
    return {
        matvecBatch,
        gemmaSetupStats: parameters.stats,
        gemmaQueryTile: (half) => createGemmaQueryTile(device, half, gemmaBenchmark?.profiler),
        beginGemmaProjections(position) {
            gemmaBenchmark?.profiler?.position(position);
            if (weightCache) gemmaPipelines.projectionCache ??= createGemmaProjectionCache(device);
        },
        endGemmaProjections() {
            gemmaPipelines.projectionCache?.close();
            gemmaPipelines.projectionCache = null;
        },
        beginGemmaPrefill(promptRows, batchRows, options = {}) {
            const { budget, decodeTotal } = typeof options === "number" ? { budget: options } : options;
            releaseGemmaHandoff();
            prefillWeightLimit = weightCache?.stats().gpuLimit;
            if (prefillWeightLimit) {
                gemmaPipelines.prefillKv = createGemmaPrefillKv(device, promptRows, batchRows, budget, decodeTotal);
            }
        },
        releaseGemmaPrefillScratch(keepKv = false) {
            gemmaPipelines.rotations?.clear();
            gemmaPipelines.prefillScratch?.clear();
            parameters.checkBudget();
            if (keepKv && gemmaPipelines.prefillKv?.bytes) return gemmaPipelines.prefillKv.stats;
            return releaseGemmaHandoff();
        },
        releaseGemmaHandoff,
        gemmaPrefillRows: wideText ? gemmaTextBatch : undefined,
        // The largest 12B FFN activation at 192 rows needs 11.25 MiB and
        // 23,040 groups. Check both even when a packed path skips GeGLU.
        gemmaWideRows(hidden) {
            return wideText ? [128, 160, 192].filter((rows) =>
                rows * hidden * 4 <= storageBytes && Math.ceil(rows * hidden / 128) <= workgroups) : [];
        },
        gemmaWeightLimit: () => weightCache?.stats().gpuLimit,
        async gemmaMatvec(tensor, inputs) {
            gemmaProjection ??= createGemmaProjection(device, signal, weightCache, gemmaPipelines);
            return gemmaProjection.project([tensor], inputs);
        },
        async gemmaQkv(tensors, inputs) {
            gemmaProjection ??= createGemmaProjection(device, signal, weightCache, gemmaPipelines);
            return gemmaProjection.project(tensors, inputs, "parallel");
        },
        async gemmaPrefillAttention(tensors, inputs, options) {
            if (!checkGemmaWeightCache()) return null;
            gemmaProjection ??= createGemmaProjection(device, signal, weightCache, gemmaPipelines);
            return gemmaProjection.project(tensors, inputs, "attention", options);
        },
        async gemmaPrefillLayer(tensors, inputs, options) {
            if (!checkGemmaWeightCache()) return null;
            gemmaProjection ??= createGemmaProjection(device, signal, weightCache, gemmaPipelines);
            return gemmaProjection.project(tensors, inputs, "layer", options);
        },
        async gemmaPrefillLayers(layers, inputs) {
            if (!checkGemmaWeightCache()) return null;
            gemmaProjection ??= createGemmaProjection(device, signal, weightCache, gemmaPipelines);
            return gemmaProjection.prefillLayers(layers, inputs);
        },
        async gemmaPagedFfn(tensors, inputs, options) {
            gemmaProjection ??= createGemmaProjection(device, signal, weightCache, gemmaPipelines);
            return gemmaProjection.pagedFfn(tensors, inputs, options);
        },
        async gemmaFfn(gate, up, down, inputs) {
            gemmaProjection ??= createGemmaProjection(device, signal, weightCache, gemmaPipelines);
            return gemmaProjection.project([gate, up, down], inputs, "ffn");
        },
        async gemmaResident(model, histories, total, onOptimization) {
            if (!weightCache) return null;
            try {
                const { createGemmaResident } = await import("./gemma4-resident.js");
                if (gemmaPipelines.prefillKv) checkGemmaWeightCache();
                return await createGemmaResident(device, weightCache, gemmaPipelines, model, histories, total, signal, onOptimization);
            } finally {
                // A failed plan or a second initialization must start from host KV.
                releaseGemmaHandoff();
            }
        },
        async mistralFfn(up, down, inputs, clamp, routes) {
            signal?.throwIfAborted();
            mistralFfn ??= await createMistralFfn(device, flash, signal, weightCache);
            signal?.throwIfAborted();
            return mistralFfn(up, down, inputs, clamp, routes);
        },
        async matvec(tensor, input, start, count, options) {
            return (await matvecBatch(tensor, [input], start, count, options))[0];
        },
        async attention(q, kv, sinks, width, keyWidth = width, values = null, kvHeads = 1) {
            signal?.throwIfAborted();
            const heads = q.length / width;
            const rows = kv.length / (width * kvHeads);
            if (!Number.isInteger(width) || width < 1 || width > 576 || !Number.isInteger(rows) ||
                rows < 1 || kv.byteLength + (values?.byteLength ?? 0) > storageBytes || heads < 1 || heads > workgroups ||
                !Number.isInteger(heads) || (sinks && sinks.length !== heads) ||
                !Number.isInteger(kvHeads) || kvHeads < 1 || heads % kvHeads !== 0 ||
                (values ? (sinks || values.length !== kv.length) : kvHeads !== 1) ||
                !Number.isInteger(keyWidth) || keyWidth < 1 || q.byteLength + (sinks?.byteLength ?? 0) > storageBytes) {
                throw new Error("Invalid mixed-attention shape or WebGPU capacity exceeded.");
            }
            const input = new Float32Array(q.length + (sinks ? heads : 0));
            input.set(q);
            if (sinks) input.set(sinks, q.length);
            const params = new Uint32Array([width, rows, values ? kvHeads : heads, 0]);
            if (!sinks) new Float32Array(params.buffer)[3] = (values ? -1 : 1) / Math.sqrt(keyWidth);
            let data = kv;
            if (values) {
                data = new Float32Array(kv.length + values.length);
                data.set(kv);
                data.set(values, kv.length);
            }
            const attend = await loadAttend();
            signal?.throwIfAborted();
            return attend(data, input, params, heads, q.length);
        },
        async indexScores(q, keys, weights, width) {
            const heads = weights.length;
            const input = new Float32Array(q.length + heads);
            if (width < 1 || heads < 1 || input.byteLength > storageBytes || heads * width !== q.length) {
                throw new Error("Invalid indexer shape or WebGPU capacity exceeded.");
            }
            input.set(q);
            input.set(weights, q.length);
            const tile = Math.min(workgroups, 2048, Math.floor(storageBytes / (4 * width)));
            signal?.throwIfAborted();
            const indexScores = await loadIndexScores();
            const result = new Float32Array(keys.length);
            for (let offset = 0; offset < keys.length; offset += tile) {
                signal?.throwIfAborted();
                const rows = Math.min(tile, keys.length - offset);
                const kv = new Float32Array(rows * width);
                for (let i = 0; i < rows; i++) kv.set(keys[offset + i], i * width);
                result.set(await indexScores(kv, input, new Uint32Array([width, rows, heads, 0]), rows, rows), offset);
            }
            if (result.some((v) => !Number.isFinite(v))) throw new Error("Nonfinite indexer score.");
            return result;
        },
    };
}

function encodeGemmaProjection(device, pass, plan, from, to, params, offsets, batch, align, first, last, weightAt, grid, scratch) {
    const { rows, packed, tiled, tile, layout, pipeline } = plan;
    plan.benchmark?.projection(plan.ffnRows === 2 ? "ffnPairs" : plan.ffnRows === 1 ? "ffnSingle" :
        tiled ? (plan.compact ? "tiledTail" : "tiled") : !packed ? "plain" : batch === 1 ? "single" :
        plan.tokens === 8 ? "packed8" : "packed4", last - first);
    pass.setPipeline(pipeline);
    for (let i = first; i < last; i++) {
        const weight = weightAt(i);
        const create = () => {
            const entries = [weight, from, to, params, ...(!packed ? [grid] : [])]
                .map((resource, binding) => ({ binding, resource: resource.buffer ? resource : { buffer: resource } }));
            entries.push({ binding: entries.length, resource: { buffer: offsets, offset: i * align, size: 16 } });
            return device.createBindGroup({ layout, entries });
        };
        pass.setBindGroup(0, scratch ? scratch.bind(pipeline, offsets, i, weight, create) : create());
        const count = Math.min(tile, rows - i * tile);
        if (tiled) pass.dispatchWorkgroups(Math.ceil(count / 16), Math.ceil(batch / 16));
        else pass.dispatchWorkgroups(plan.ffnRows === 2 ? Math.ceil(count / 2) : count, packed ? Math.ceil(batch / plan.tokens) : batch);
    }
}

async function runGemmaResidentPrefill(device, signal, cache, parts, input, batch, align, pipelines, retry = false) {
    const { parameters, prefillKv: retained } = pipelines;
    const pool = retry ? null : pipelines.prefillScratch;
    const outWidth = parts[0].geometry.outWidth, outBytes = batch * outWidth * 4;
    const storage = GPUBufferUsage.STORAGE, uniform = GPUBufferUsage.UNIFORM, buffers = [];
    const workspaces = new Map(), kvOffsets = [], bindings = [];
    let readbackBytes = outBytes;
    for (const { geometry } of parts) {
        kvOffsets.push(readbackBytes);
        readbackBytes += geometry.historyBytes;
    }
    const make = (size, usage) => {
        const buffer = pool ? pool.take(size, usage) : device.createBuffer({ size, usage });
        buffers.push(buffer);
        return buffer;
    };
    const upload = (values, usage = storage) => {
        const buffer = make(values.byteLength, usage | GPUBufferUsage.COPY_DST);
        device.queue.writeBuffer(buffer, 0, values);
        return buffer;
    };
    const phaseBuffer = pool ? pipelines.rotations.forBatch(parts[0].options.rotation.batch)
        : (rotation) => upload(new Float32Array(rotation.data));
    const fixed = parameters.bind(upload);
    const spans = (plan) => fixed.table(`spans:${plan.rows}:${plan.tile}:${+plan.gated}`, plan.spans);
    const scratch = (name, size, usage = storage) => {
        const key = `${name}:${size}`;
        if (!workspaces.has(key)) workspaces.set(key, make(size, usage));
        return workspaces.get(key);
    };
    function run(pass, pipeline, bindings, x, y = 1) {
        const entries = Object.entries(bindings).map(([binding, buffer]) => ({ binding: Number(binding), resource: { buffer } }));
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }));
        pass.dispatchWorkgroups(x, y);
    }
    function encode(encoder, act, readback, { plans, geometry, options }, weights, kvOffset) {
        const { end, width, heads, window, stride, qBytes } = geometry;
        const { writeQkv, attend, rotation, qNorm, kNorm, epsilon, layer } = options;
        const qWidth = plans[0].rows, kvWidth = stride / 2, qHeads = qWidth / width;
        const attentionOut = window ? 3 : 2;
        const q = scratch("q", batch * qWidth * 4);
        const k = scratch("k", batch * kvWidth * 4), v = window ? scratch("v", batch * kvWidth * 4) : k;
        const query = scratch("query", qBytes), mix = scratch("mix", batch * qWidth * 4);
        const kv = bindGemmaPrefillKv(device, geometry, make, retained);
        bindings.push(kv);
        const projected = scratch("projected", outBytes, storage | (layer ? 0 : GPUBufferUsage.COPY_SRC));
        const scales = fixed.qk(options.owner, qNorm, kNorm);
        const profile = pipelines.benchmark?.profiler;
        let pass = profile?.begin(encoder, "qkv") ?? encoder.beginComputePass();
        const project = (index, from, to) => {
            const plan = plans[index];
            encodeGemmaProjection(device, pass, plan, from, to, fixed.uniform(plan.shape), spans(plan),
                batch, align, 0, plan.tiles, (i) => weights[index][i]);
        };
        const normParams = fixed.uniform(Float32Array.of(epsilon, 1, 0, 0));
        const normalize = (pipeline, from, scale, to, params = normParams) =>
            run(pass, pipeline, [from, fixed.vector(scale), to, params], batch);
        const normalized = layer ? scratch("normalized", input.byteLength) : act;
        if (layer) normalize(layer.norm, act, layer.attnScale, normalized);
        project(0, normalized, q);
        project(1, normalized, k);
        if (v !== k) project(2, normalized, v);
        if (profile) pass = profile.begin(encoder, "attentionKv", pass);
        run(pass, writeQkv, { 3: normParams,
            4: q, 5: k, 6: v, 7: scales, 8: phaseBuffer(rotation), 9: query, 10: kv.buffer,
            11: fixed.uniform(Uint32Array.of(width, qHeads, heads, window)),
            12: upload(Uint32Array.of(end, kv.slot, 0, 0), uniform) }, qHeads + 2 * heads, batch);
        const dims = options.queryTile ? Uint32Array.of(width, qHeads, heads, kv.base, 0, 1)
            : Uint32Array.of(width, qHeads, heads, kv.base);
        run(pass, attend, [kv.buffer, query, mix, upload(dims, uniform)], qHeads, options.queryTile ? Math.ceil(batch / 4) : batch);
        if (profile) pass = profile.begin(encoder, "attentionOutput", pass);
        project(attentionOut, mix, projected);
        if (layer) {
            normalize(layer.residual, projected, layer.postAttn, act);
            normalize(layer.norm, act, layer.ffnScale, normalized);
            const elements = batch * plans[attentionOut + 1].rows;
            const gate = scratch("gate", elements * 4);
            const g = plans[attentionOut + 1], u = plans[attentionOut + 2];
            if (layer.packedGateUp && !g.ffnRows && g.tensor.type === Q4_0 && u.tensor.type === Q4_0) {
                if (profile) pass = profile.begin(encoder, "ffnGateUp", pass);
                pipelines.benchmark?.projection("intelGateUp", g.tiles);
                const params = fixed.uniform(g.shape), gateSpans = spans(g);
                for (let i = 0; i < g.tiles; i++) {
                    pass.setPipeline(layer.packedGateUp);
                    pass.setBindGroup(0, device.createBindGroup({ layout: layer.packedGateUp.getBindGroupLayout(0), entries: [
                        { binding: 0, resource: { buffer: weights[attentionOut + 1][i] } },
                        { binding: 1, resource: { buffer: normalized } },
                        { binding: 2, resource: { buffer: gate } },
                        { binding: 3, resource: { buffer: params } },
                        { binding: 4, resource: { buffer: gateSpans, offset: i * align, size: 16 } },
                        { binding: 5, resource: { buffer: weights[attentionOut + 2][i] } },
                    ] }));
                    pass.dispatchWorkgroups(Math.min(g.tile, g.rows - i * g.tile), Math.ceil(batch / 4));
                }
            } else {
                const up = u.gated ? gate : scratch("up", elements * 4);
                if (profile) pass = profile.begin(encoder, "ffnGate", pass);
                project(attentionOut + 1, normalized, gate);
                if (profile) pass = profile.begin(encoder, "ffnUp", pass);
                project(attentionOut + 2, normalized, up);
                if (!u.gated) run(pass, layer.gelu, { 0: up, 2: gate }, Math.ceil(elements / 128));
            }
            if (profile) pass = profile.begin(encoder, "ffnDown", pass);
            project(attentionOut + 3, gate, projected);
            normalize(layer.residual, projected, layer.postFfn, act,
                fixed.uniform(Float32Array.of(epsilon, layer.factor, 0, 0)));
        }
        pass.end();
        kv.read(encoder, readback, kvOffset);
        return layer ? act : projected;
    }
    let reusable = false;
    try {
        const result = await withGpuErrors(device, "Gemma resident prefill", async () => {
            let readback;
            const found = await cache.useResidentBatch(parts.flatMap(({ plans }) => plans), (weights) => {
                const act = upload(input, storage | GPUBufferUsage.COPY_SRC);
                readback = make(readbackBytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
                const encoder = device.createCommandEncoder();
                let offset = 0, output;
                for (const [index, part] of parts.entries()) {
                    signal?.throwIfAborted();
                    const end = offset + part.plans.length;
                    output = encode(encoder, act, readback, part, weights.slice(offset, end), kvOffsets[index]);
                    offset = end;
                }
                encoder.copyBufferToBuffer(output, 0, readback, 0, outBytes);
                device.queue.submit([encoder.finish()]);
            });
            if (!found) return null;
            await readback.mapAsync(GPUMapMode.READ);
            let values;
            try { values = new Float32Array(readback.getMappedRange().slice(0)); }
            finally { readback.unmap(); }
            signal?.throwIfAborted();
            if (values.subarray(0, outBytes / 4).some((value) => !Number.isFinite(value))) throw new Error("Nonfinite Gemma resident prefill output.");
            return { output: Array.from({ length: batch }, (_, i) => values.subarray(i * outWidth, (i + 1) * outWidth)),
                kv: parts.map(({ geometry }, i) => gemmaKvView(values.buffer, kvOffsets[i], geometry.historyBytes, geometry.history.half)) };
        });
        if (result) for (const binding of bindings) binding.commit();
        reusable = Boolean(result);
        return result;
    } finally {
        if (reusable && pool) for (const buffer of buffers) pool.release(buffer);
        else {
            for (const buffer of buffers) buffer.destroy();
            pool?.clear();
        }
    }
}

// Both projections write the same scratch buffer. Keep the residual on the
// GPU until the down projection has finished and the layer scale is applied.
function pagedFfnBuffers(device, make, scratch, options, projected, batch, width) {
    const { rows, norm, residual, epsilon, factor, postAttn, ffnScale, postFfn } = options;
    const { STORAGE, COPY_DST, COPY_SRC, UNIFORM } = GPUBufferUsage;
    const values = new Float32Array(batch * width);
    rows.forEach((row, i) => values.set(row, i * width));
    // The scratch layout can outlive a layer. Refresh every layer's scales
    // and residuals even when its dimensions match the previous layer.
    function upload(data, usage = STORAGE) {
        const buffer = make(data.byteLength, usage | COPY_DST);
        device.queue.writeBuffer(buffer, 0, data);
        return buffer;
    }
    const act = upload(values, STORAGE | COPY_SRC);
    const normalized = make(values.byteLength, STORAGE);
    const params = upload(Float32Array.of(epsilon, 1, 0, 0), UNIFORM);
    const final = upload(Float32Array.of(epsilon, factor, 0, 0), UNIFORM);
    function dispatch(shader, from, scale, to, uniform) {
        // Each scale buffer is unique to this dispatch within a layout.
        const weights = upload(scale);
        const create = () => {
            const entries = [from, weights, to, uniform].map((buffer, binding) => ({ binding, resource: { buffer } }));
            return device.createBindGroup({ layout: shader.getBindGroupLayout(0), entries });
        };
        const group = scratch ? scratch.bind(shader, weights, 0, from, create) : create();
        return (pass) => {
            pass.setPipeline(shader);
            pass.setBindGroup(0, group);
            pass.dispatchWorkgroups(batch);
            return to;
        };
    }
    const addAttention = dispatch(residual, projected, postAttn, act, params);
    const normalize = dispatch(norm, act, ffnScale, normalized, params);
    return {
        normalized,
        afterAttention(pass) {
            addAttention(pass);
            return normalize(pass);
        },
        afterFfn: dispatch(residual, projected, postFfn, act, final),
    };
}

function createGemmaProjection(device, signal, cache, gemmaPipelines) {
    const { benchmark } = gemmaPipelines;
    const { pipeline } = gemmaShaders(device);
    let fusedUnavailable = false, layerUnavailable = false, groupUnavailable = false, pagedUnavailable = false;
    const storage = GPUBufferUsage.STORAGE;
    const max = storageLimit(device.limits), groups = device.limits.maxComputeWorkgroupsPerDimension;
    const offsetStride = Math.max(16, device.limits.minUniformBufferOffsetAlignment);

    function residentGeometry(tensors, batch, history, fullLayer) {
        const { width, window, heads, end, stride } = history;
        const out = window ? 3 : 2, output = tensors[out], columns = tensors[0].columns;
        const qHeads = tensors[0].rows / width;
        const first = Math.max(0, window ? end + 1 - window : 0);
        const rowBytes = gemmaKvRowBytes(history), kvBytes = (end + batch - first) * rowBytes;
        const qBytes = batch * (tensors[0].rows + 2) * 4, historyBytes = batch * rowBytes;
        if (fusedUnavailable || (fullLayer && layerUnavailable) || batch < gemmaMinFusedRows || batch > groups ||
            device.limits.maxComputeInvocationsPerWorkgroup < 128 || device.limits.maxComputeWorkgroupSizeX < 128 ||
            width > 512 || width % (history.half ? 4 : 2) || !Number.isInteger(qHeads) || qHeads % heads || qHeads + 2 * heads > groups ||
            kvBytes > Math.min(max, gemmaPrefillSlabLimit) ||
            Math.max(qBytes, batch * output.rows * 4 + historyBytes, columns * batch * 4) > max ||
            tensors.some(({ type }) => !isPacked(type)) || output.columns !== tensors[0].rows ||
            tensors.slice(0, out).some((tensor, i) => tensor.columns !== columns || (i > 0 && tensor.rows * 2 !== stride))) return null;
        if (fullLayer) {
            const [gate, up, down] = tensors.slice(out + 1);
            const elements = gate.rows * batch;
            if (output.rows !== columns || gate.columns !== columns || up.columns !== columns ||
                gate.rows !== up.rows || down.columns !== gate.rows || down.rows !== columns ||
                elements * 4 > max || Math.ceil(elements / 128) > groups) return null;
        }
        return { first, end, width, heads, window, stride, kvBytes, qBytes, historyBytes, history, outWidth: output.rows };
    }

    function weightTiles(tensors) {
        return tensors.map((tensor) => {
            const { type, columns, rows } = tensor;
            const stride = flashRowBytes(type, columns);
            return { tensor, rows, stride, tile: gemmaPipelines.tileRows(stride) };
        });
    }

    async function projectionPlans(tilesToRead, batch, ffn = false) {
        const plans = [];
        // The last 16-token group can use just the low accumulator in each lane.
        const tail = batch % 16;
        const compactTail = benchmark?.variant.compactTail && tail > 0 && tail <= 8;
        // The dedicated experiment changes only Q4_0 FFN projections at
        // eight-token batch sizes. Keep attention and shorter tails on auto.
        const autoEight = batch % 8 === 0 || batch > 32;
        const testRows = benchmark?.variant.ffnRows;
        const ffnStart = ffn ? tilesToRead.length - 3 : benchmark?.singleFfn ? 0 : tilesToRead.length;
        const eligible = testRows && autoEight && ffnStart < tilesToRead.length &&
            tilesToRead.slice(ffnStart).every(({ tensor }) => tensor.type === Q4_0);
        for (const { tensor, rows, stride, tile } of tilesToRead) {
            const { type, columns } = tensor, packed = isPacked(type);
            if (tile < 1 || !(packed || [F32, F16, BF16].includes(type))) throw new Error("Unsupported Gemma matrix layout.");
            const ffnRows = eligible && plans.length >= ffnStart ? testRows : undefined;
            const portableRows = ffnRows ? 8 : benchmark?.variant.packedRows;
            const tiled = packed && batch >= 8 && !portableRows && gemmaPipelines.packedPrefill !== null;
            // Standalone FFNs and fused layers both end in gate, up, down.
            // Only the portable packed shader interprets span.x as a GeGLU flag.
            const portable = packed && !tiled;
            // Limit overlapping tail work to wide batches. Short uneven batches
            // keep their four-token kernel and single-token decode is unchanged.
            const eight = portableRows ? portableRows === 8 && batch >= 8 : autoEight;
            const tokens = portable && eight ? 8 : 4;
            const gated = portable && ffn && plans.length === tilesToRead.length - 2;
            const compact = tiled && compactTail;
            const pipeline = tiled ? await gemmaPipelines.packedPrefill(compact)
                : portable && batch === 1 ? await gemmaPipelines.packedDecode()
                : ffnRows === 2 ? await gemmaPipelines.ffnPairs()
                : tokens === 8 ? await gemmaPipelines.packedEight()
                : packed ? await gemmaPipelines.packed() : await gemmaPipelines.generic();
            const tiles = Math.ceil(rows / tile);
            const spans = () => {
                const table = new Uint32Array(tiles * offsetStride / 4);
                for (let i = 0; i < tiles; i++) table.set([+gated, i * tile, rows, 0xbf800000], i * offsetStride / 4);
                return table;
            };
            plans.push({ benchmark, tensor, rows, packed, tiled, compact, stride, tile, tiles, spans, pipeline, tokens, gated, ffnRows, layout: pipeline.getBindGroupLayout(0),
                shape: Uint32Array.of(columns, stride, type, packed ? batch : 1) });
        }
        return plans;
    }

    function packInput(inputs, columns) {
        const a = new Float32Array(inputs.length * columns);
        inputs.forEach((row, i) => a.set(row, i * columns));
        return a;
    }

    async function residentOptions(options, fullLayer, history) {
        const constants = { kv_half: +history.half };
        const [writeQkv, attend, [rotation, qNorm, kNorm, postAttn, ffnScale, postFfn, [factor]], layer, attnScale] =
            await Promise.all([
                pipeline("resident", "gemma_prefill_qkv", constants),
                options.queryTile?.pipeline ?? pipeline("attention", "gemma_attend_prefill_resident", constants),
                options.parameters,
                fullLayer ? Promise.all([
                    pipeline("resident", "gemma_prefill_norm"),
                    pipeline("resident", "gemma_prefill_residual"),
                    gemmaPipelines.packedPrefill ? gemmaPipelines.gelu() : null,
                    benchmark?.variant.intelFfn === false ? null : gemmaPipelines.packedGateUp?.(),
                ]) : null,
                options.attnScale,
            ]);
        return { owner: options.owner, writeQkv, attend, queryTile: options.queryTile, rotation, qNorm, kNorm, epsilon: options.epsilon, layer: layer && {
            norm: layer[0], residual: layer[1], gelu: layer[2], packedGateUp: layer[3], attnScale, postAttn, ffnScale, postFfn, factor,
        } };
    }

    async function runResident(parts, input, batch) {
        const { prefillScratch: pool, prefillKv, parameters, rotations } = gemmaPipelines;
        parameters.checkBudget();
        try {
            return await runGemmaResidentPrefill(device, signal, cache, parts, input, batch, offsetStride, gemmaPipelines);
        } catch (error) {
            rotations?.clear();
            parameters.clear(error);
            if (!pool || !(error instanceof WebGpuMemoryError)) throw error;
            // Release persistent KV too. Retry from host pages and keep retention
            // disabled for the remaining batches of this prompt.
            prefillKv?.release();
            signal?.throwIfAborted();
            return runGemmaResidentPrefill(device, signal, cache, parts, input, batch, offsetStride, gemmaPipelines, true);
        }
    }

    async function prefillLayers(layers, inputs) {
        if (groupUnavailable || layers.length < 2) return null;
        const batch = inputs.length, columns = inputs[0].length;
        const candidates = [];
        let kvBytes = 0, readbackBytes = batch * columns * 4;
        for (const layer of layers) {
            const geometry = residentGeometry(layer.tensors, batch, layer.history, true);
            if (!geometry || geometry.outWidth !== columns || kvBytes + geometry.kvBytes > 64 * 1024 ** 2 ||
                readbackBytes + geometry.historyBytes > max) break;
            const tiles = weightTiles(layer.tensors);
            if (tiles.some(({ tile }) => tile < 1)) break;
            candidates.push({ layer, geometry, tiles });
            kvBytes += geometry.kvBytes;
            readbackBytes += geometry.historyBytes;
        }
        if (candidates.length < 2 || !await cache.useResidentBatch(candidates.flatMap(({ tiles }) => tiles))) return null;
        try {
            const parts = await Promise.all(candidates.map(async ({ layer, geometry, tiles }) => {
                const [plans, options] = await Promise.all([projectionPlans(tiles, batch, true), residentOptions(layer.prepare(), true, layer.history)]);
                return { plans, geometry, options };
            }));
            return await runResident(parts, packInput(inputs, columns), batch);
        } catch (error) {
            if (!(error instanceof WebGpuMemoryError)) throw error;
            groupUnavailable = true;
            console.warn("Not enough WebGPU memory for Gemma multi-layer prefill; using per-layer fallback.", error);
            return null;
        }
    }

    async function pagedFfn(tensors, inputs, options) {
        const [out, gate, up, down] = tensors;
        const batch = inputs.length, width = out.rows;
        if (pagedUnavailable || !tensors.every((tensor) => isPacked(tensor.type)) ||
            gate.columns !== width || up.columns !== width || up.rows !== gate.rows ||
            down.columns !== gate.rows || down.rows !== width || options.rows.length !== batch ||
            options.rows.some((row) => row.length !== width) ||
            [options.postAttn, options.ffnScale, options.postFfn].some((v) => v.length !== width)) return null;
        try {
            const [norm, residual] = await Promise.all([
                pipeline("resident", "gemma_prefill_norm"),
                pipeline("resident", "gemma_prefill_residual"),
            ]);
            const result = await project(tensors, inputs, "pagedFfn", { ...options, norm, residual });
            benchmark?.projection("pagedFfn", 1);
            return result;
        } catch (error) {
            if (!(error instanceof WebGpuMemoryError)) throw error;
            signal?.throwIfAborted();
            gemmaPipelines.projectionCache?.close();
            pagedUnavailable = true;
            return null;
        }
    }

    async function project(tensors, inputs, mode, options) {
        const batch = inputs.length, columns = tensors[0].columns, rows = tensors.at(-1).rows;
        const paged = mode === "pagedFfn", ffn = paged || mode === "ffn";
        const parallel = mode === "parallel", fullLayer = mode === "layer";
        const attention = mode === "attention" || fullLayer;
        const elements = ffn ? tensors.at(-3).rows * batch : 0;
        const results = parallel ? tensors.map((tensor) => tensor.rows) : [rows];
        const bytes = batch * 4 * results.reduce((sum, width) => sum + width, 0);
        const geometry = attention ? residentGeometry(tensors, batch, options.history, fullLayer) : null;
        if (attention && !geometry) return null;
        if (!batch || batch > groups || Math.max(bytes, columns * batch * 4, elements * 4) > max ||
            inputs.some((input) => input.length !== columns) || (parallel && tensors.some((tensor) => tensor.columns !== columns)) ||
            (ffn && Math.ceil(elements / 128) > groups) || (mode === "ffn" && (tensors[1].columns !== columns ||
                tensors[1].rows !== tensors[0].rows || tensors[2].columns !== tensors[0].rows))) {
            throw new Error("Gemma projection exceeds WebGPU limits or has an unsupported weight layout.");
        }
        const tilesToRead = weightTiles(tensors);
        if (attention && (tilesToRead.some(({ tile }) => tile < 1) || !await cache.useResidentBatch(tilesToRead))) return null;
        const plans = await projectionPlans(tilesToRead, batch, ffn || fullLayer);
        const geluPipeline = ffn && !plans.at(-2).gated ? await gemmaPipelines.gelu() : null;
        const a = packInput(inputs, columns);

        if (attention) {
            try {
                const part = { plans, geometry, options: await residentOptions(options, fullLayer, options.history) };
                const result = await runResident([part], a, batch);
                return result && { output: result.output, kv: result.kv[0] };
            } catch (error) {
                if (!(error instanceof WebGpuMemoryError)) throw error;
                if (fullLayer) layerUnavailable = true;
                else fusedUnavailable = true;
                console.warn(`Not enough WebGPU memory for Gemma resident prefill ${fullLayer ? "layer" : "attention"}; using fallback.`, error);
                return null;
            }
        }

        const pool = gemmaPipelines.projectionCache;
        let stream, usedScratch;
        async function forward() {
            stream = null;
            const buffers = [];
            if (pool && cache?.stream?.windowBytes === 0) pool.close();
            const scratch = pool?.take(plans, batch, mode);
            usedScratch = Boolean(scratch);
            let success = false;
            try {
                const make = scratch?.make ?? ((size, usage, data) => {
                    const buffer = device.createBuffer({ size, usage });
                    buffers.push(buffer);
                    if (data) device.queue.writeBuffer(buffer, 0, typeof data === "function" ? data() : data);
                    return buffer;
                });
                const run = async (input, grid) => {
                    const readback = make(bytes, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
                    const uniform = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
                    stream = createGemmaWeightStream(device, cache, plans, signal, scratch?.stage ?? make,
                        benchmark?.variant.streamWindowBytes, benchmark?.variant.streamDepth);
                    let queued = 0;
                    let nextRead, allowReadAhead = true;
                    const windowEnd = ({ tile, stride, tiles }, first, pendingBytes) =>
                        Math.min(first + Math.max(1, Math.floor((weightUploadWindow - pendingBytes) / (tile * stride))), tiles);
                    async function project(plan, from, to, copyOffset, finish) {
                        const { tensor, rows, stride, tile, tiles, spans, shape } = plan;
                        const copyResult = copyOffset !== undefined, resultBytes = batch * rows * 4;
                        const params = make(shape.byteLength, uniform, shape);
                        const offsets = make(tiles * offsetStride, uniform, spans);
                        const command = (first, last, weightAt) => {
                            const encoder = device.createCommandEncoder();
                            const pass = benchmark?.profiler?.begin(encoder, tensor) ?? encoder.beginComputePass();
                            encodeGemmaProjection(device, pass, plan, from, to, params, offsets, batch,
                                offsetStride, first, last, weightAt, grid, scratch);
                            // Append the dependent dispatches to the final tile's pass.
                            const result = last === tiles && finish ? finish(pass) : to;
                            pass.end();
                            if (copyResult && last === tiles) encoder.copyBufferToBuffer(result, 0, readback, copyOffset, resultBytes);
                            device.queue.submit([encoder.finish()]);
                        };
                        const submitted = await cache?.useResident(tensor, rows, tile, stride, (weights) => {
                            const group = Math.max(1, Math.floor(128 * 1024 * 1024 / (tile * stride)));
                            for (let first = 0; first < tiles; first += group) {
                                signal?.throwIfAborted();
                                command(first, Math.min(first + group, tiles), (i) => weights[i]);
                            }
                        });
                        if (submitted) return;
                        for (let i = 0; i < tiles;) {
                            signal?.throwIfAborted();
                            if (stream && !nextRead) {
                                const last = await stream.submit(plan, i, command);
                                if (last > i) {
                                    i = last;
                                    continue;
                                }
                            }
                            const row = i * tile, count = Math.min(tile, rows - row);
                            const end = windowEnd(plan, i, queued);
                            const groupBytes = (Math.min(end * tile, rows) - row) * stride;
                            if (nextRead && (nextRead.plan !== plan || nextRead.first !== i || nextRead.last !== end)) {
                                allowReadAhead = false;
                            }
                            const current = allowReadAhead ? nextRead ?? cache?.prefetchColdDense(plan, i, end) : null;
                            nextRead = null;
                            if (current) {
                                const nextPlan = end < tiles ? plan : plans[plans.indexOf(plan) + 1];
                                if (nextPlan) {
                                    const nextStart = end < tiles ? end : 0, total = queued + groupBytes;
                                    const pending = total >= weightUploadWindow && !(copyResult && end === tiles) ? 0 : total;
                                    // Only one future file window is retained while this one is uploaded and dispatched.
                                    nextRead = cache.prefetchColdDense(nextPlan, nextStart,
                                        windowEnd(nextPlan, nextStart, pending), current.paddedBytes);
                                }
                            }
                            if ((current || end > i + 1) && await cache?.useColdDense(plan, i, end,
                                (weights) => command(i, end, (index) => weights[index - i]), current)) {
                                queued += groupBytes;
                                i = end;
                            } else {
                                if (current) {
                                    nextRead = null;
                                    allowReadAhead = false;
                                }
                                const size = count * stride, submit = (weights) => command(i, i + 1, () => weights);
                                await withWeightTile(cache, tensor, row, count, size, signal,
                                    (bytes) => ArrayBuffer.isView(bytes) ? withStorageInputs(device, [bytes], submit) : submit(bytes));
                                queued += size;
                                i++;
                            }
                            if (queued >= weightUploadWindow && !(copyResult && i === tiles)) {
                                const done = device.queue.onSubmittedWorkDone();
                                if (benchmark?.drain) await benchmark.drain(done);
                                else await done;
                                queued = 0;
                            }
                        }
                    }
                    if (ffn) {
                        const output = make(bytes, paged ? storage : storage | GPUBufferUsage.COPY_SRC);
                        const gate = make(elements * 4, storage);
                        const up = plans.at(-2).gated ? gate : make(elements * 4, storage);
                        const bridge = paged ? pagedFfnBuffers(device, make, scratch, options, output, batch, rows) : null;
                        if (bridge) await project(plans[0], input, output, undefined, bridge.afterAttention);
                        const normalized = bridge ? bridge.normalized : input;
                        await project(plans.at(-3), normalized, gate);
                        await project(plans.at(-2), normalized, up);
                        signal?.throwIfAborted();
                        if (geluPipeline) {
                            const encoder = device.createCommandEncoder();
                            const pass = benchmark?.profiler?.begin(encoder, "ffnUp") ?? encoder.beginComputePass();
                            pass.setPipeline(geluPipeline);
                            pass.setBindGroup(0, device.createBindGroup({ layout: geluPipeline.getBindGroupLayout(0), entries: [
                                { binding: 0, resource: { buffer: up } }, { binding: 2, resource: { buffer: gate } },
                            ] }));
                            pass.dispatchWorkgroups(Math.ceil(elements / 128));
                            pass.end();
                            device.queue.submit([encoder.finish()]);
                        }
                        await project(plans.at(-1), gate, output, 0, bridge?.afterFfn);
                    } else {
                        let offset = 0;
                        for (const plan of plans) {
                            const size = batch * plan.rows * 4, output = make(size, storage | GPUBufferUsage.COPY_SRC);
                            await project(plan, input, output, offset);
                            offset += size;
                        }
                    }
                    await readback.mapAsync(GPUMapMode.READ);
                    const values = new Float32Array(readback.getMappedRange()).slice();
                    readback.unmap();
                    if (values.some((value) => !Number.isFinite(value))) throw new Error("Nonfinite Gemma projection result.");
                    let offset = 0;
                    const vectors = results.map((width) => {
                        const rows = inputs.map((_, i) => values.subarray(offset + i * width, offset + (i + 1) * width));
                        offset += rows.length * width;
                        return rows;
                    });
                    return parallel ? vectors : vectors[0];
                };
                const result = await withGpuErrors(device, "Gemma projection", () => {
                    if (!scratch) return withStorageInputs(device, plans.every(({ packed }) => packed) ? [a] : [a, iq2Grid], run);
                    const input = make(a.byteLength, storage | GPUBufferUsage.COPY_DST);
                    device.queue.writeBuffer(input, 0, a);
                    return run(input);
                });
                success = true;
                return result;
            } finally {
                scratch?.release(success);
                buffers.forEach((buffer) => buffer.destroy());
            }
        }
        try {
            return await forward();
        } catch (error) {
            if (!(error instanceof WebGpuMemoryError)) throw error;
            // The unfused path is cheaper to retry than abandoning KV or weights.
            if (paged) throw error;
            if (usedScratch || pool?.idle) {
                // An unpacked head can also need space held by earlier packed layers.
                pool.close();
                signal?.throwIfAborted();
                try { return await forward(); }
                catch (retry) { if (!(retry instanceof WebGpuMemoryError)) throw retry; }
            }
            if (stream?.used) {
                // Release staging before sacrificing persistent KV or cached weights.
                cache.stream.disable();
                signal?.throwIfAborted();
                await device.queue.onSubmittedWorkDone();
                try { return await forward(); }
                catch (retry) { if (!(retry instanceof WebGpuMemoryError)) throw retry; }
            }
            if (gemmaPipelines.prefillKv?.bytes) {
                gemmaPipelines.prefillKv.release();
                gemmaPipelines.prefillScratch.clear();
                signal?.throwIfAborted();
                try { return await forward(); }
                catch (retry) { if (!(retry instanceof WebGpuMemoryError)) throw retry; }
            }
            if (!cache?.releaseGpu()) throw error;
            signal?.throwIfAborted();
            await device.queue.onSubmittedWorkDone();
            return forward();
        }
    }

    return { project, prefillLayers, pagedFfn };
}
