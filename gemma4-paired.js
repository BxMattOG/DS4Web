// Both FFN down experiments run only in the disposable benchmark worker.
import { flashRowBytes, Q4_0, Q8_0 } from "./flash-kernels.js";
import { gemmaLayerTensors } from "./gemma4-layer.js";
import { gemmaShaders } from "./gemma4-setup.js";
import { withGpuErrors, wordBytes } from "./gpu-dispatch.js";

function downTensors({ shape, layers }, limits, multiple) {
    if (limits.maxComputeInvocationsPerWorkgroup < 128 || limits.maxComputeWorkgroupSizeX < 128 ||
        limits.maxComputeWorkgroupStorageSize < 512) {
        throw new Error("FFN decode experiments require 128-thread workgroups and 512 bytes of workgroup storage.");
    }
    const down = layers.map((layer) => layer.tensor("ffn_down"));
    if (!Number.isSafeInteger(shape.hidden) || shape.hidden < 1 || shape.hidden % multiple ||
        down.some((t) => t.type !== Q4_0 || t.columns !== shape.hidden || t.rows !== shape.embedding)) {
        throw new Error(`The experiment requires Q4_0 FFN down weights with a multiple of ${multiple} columns.`);
    }
    return down;
}

function residentBytes(tensors, tileRows) {
    // Match the cache's four-byte rounding per tile, including the final short tile.
    let minimum = 0;
    for (const { type, columns, rows } of tensors) {
        const stride = flashRowBytes(type, columns), tile = tileRows(stride);
        if (tile < 1) throw new Error("A projection row exceeds the GPU tile limit.");
        minimum += Math.floor(rows / tile) * wordBytes(tile * stride) + wordBytes((rows % tile) * stride);
    }
    return minimum;
}

export function fixedQ4Plan(model, limits, budget, tileRows) {
    downTensors(model, limits, 32);
    const firstLayer = gemmaLayerTensors(model.layers[0], model.shape.sliding[0]);
    if (firstLayer.some(({ type }) => type !== Q4_0 && type !== Q8_0)) {
        throw new Error("Fixed Q4 needs a first layer with resident Q4_0 or Q8_0 projections.");
    }
    const firstLayerBytes = residentBytes(firstLayer, tileRows);
    if (budget.gpuLimit < firstLayerBytes) {
        throw new Error("Fixed Q4 needs enough GPU weight cache for the first layer. Increase the cache or choose a synthetic resident workload.");
    }
    return { blocks: model.shape.hidden / 32, columns: model.shape.hidden, rows: model.shape.embedding, firstLayerBytes };
}

// Only specialize the shader. The resident decoder still binds its original cached tiles.
export async function prepareFixedQ4(device, plan, signal) {
    signal.throwIfAborted();
    const start = performance.now();
    const name = device.features.has("subgroups") ? "paired-subgroup" : "paired";
    const pipeline = await gemmaShaders(device).pipeline(name, "gemma_fixed_q4_down", { blocks: plan.blocks });
    signal.throwIfAborted();
    return { pipeline, projection: "fixedQ4Down", setup: { ...plan, compileMs: performance.now() - start, extraWeightBytes: 0 } };
}

export function pairedScalePlan(model, limits) {
    const { shape, layers, head, tied } = model;
    const down = downTensors(model, limits, 512);
    const original = layers.flatMap((layer, i) => gemmaLayerTensors(layer, shape.sliding[i]));
    original.push(head.tensor(tied ? "token_embd" : "output"));
    if (original.some(({ type }) => type !== Q4_0 && type !== Q8_0)) {
        throw new Error("Paired scales require resident Q4_0 or Q8_0 projections and output head.");
    }
    const stride = flashRowBytes(Q4_0, shape.hidden);
    const bytes = stride * shape.embedding * down.length;
    return { down, stride, blocks: shape.hidden / 32, bytes, original };
}

export function checkPairedScaleBudget(plan, budget, tileRows) {
    const minimum = plan.bytes + residentBytes(plan.original, tileRows);
    if (minimum > budget.gpuLimit) {
        const gib = Math.ceil(100 * minimum / 1024 ** 3) / 100;
        throw new Error(`Paired scales need at least ${gib} GiB of GPU weight cache including both layouts. Increase the GPU cache or use Synthetic · full.`);
    }
    return minimum;
}

export async function preparePairedScales(device, cache, tileRows, plan, signal) {
    const { down, stride, blocks, bytes } = plan;
    const tile = tileRows(stride);
    if (tile < 1) throw new Error("The paired FFN row exceeds the GPU tile limit.");
    const start = performance.now();
    const native = device.features.has("subgroups");
    const weights = new Map();
    function destroy() {
        for (const tiles of weights.values()) for (const buffer of tiles) buffer.destroy();
        weights.clear();
    }
    try {
        signal.throwIfAborted();
        const { pipeline } = gemmaShaders(device);
        const [pack, decode] = await Promise.all([
            pipeline("paired", "gemma_pair_scales", { blocks }),
            pipeline(native ? "paired-subgroup" : "paired", "gemma_paired_down", { blocks }),
        ]);
        const layout = pack.getBindGroupLayout(0);
        const compiled = performance.now();
        let tiles = 0;
        // Bound each submission and drain before the next memory/cancellation check.
        for (let first = 0; first < down.length; first += 4) {
            signal.throwIfAborted();
            const batch = down.slice(first, first + 4).map((tensor) => ({ tensor, rows: tensor.rows, tile, stride }));
            await withGpuErrors(device, "paired FFN packing", async () => {
                const found = await cache.useResidentBatch(batch, (sources) => {
                    const encoder = device.createCommandEncoder();
                    const pass = encoder.beginComputePass();
                    pass.setPipeline(pack);
                    for (const [i, buffers] of sources.entries()) {
                        const { tensor, rows } = batch[i], outputs = [];
                        weights.set(tensor, outputs);
                        for (const [j, source] of buffers.entries()) {
                            const count = Math.min(tile, rows - j * tile);
                            const buffer = device.createBuffer({ size: count * stride, usage: GPUBufferUsage.STORAGE });
                            outputs.push(buffer);
                            pass.setBindGroup(0, device.createBindGroup({ layout, entries: [
                                { binding: 0, resource: { buffer: source } }, { binding: 5, resource: { buffer } },
                            ] }));
                            pass.dispatchWorkgroups(count);
                            tiles++;
                        }
                    }
                    pass.end();
                    device.queue.submit([encoder.finish()]);
                });
                if (!found) throw new Error("FFN weights left the GPU cache before paired packing.");
                await device.queue.onSubmittedWorkDone();
            });
        }
        signal.throwIfAborted();
        const setup = { bytes, tiles, layers: down.length, compileMs: compiled - start, packMs: performance.now() - compiled };
        return { pipeline: decode, projection: "pairedDown", weights, setup, destroy };
    } catch (error) {
        destroy();
        throw error;
    }
}
