import { flashRowBytes, Q4_0, Q8_0 } from "./flash-kernels.js";
import { weightSize } from "./weight-cache.js";
import { kvPageRows } from "./gemma4-attention.js";
import { filterGemmaLogits, gemmaEmbedding, gemmaFrequencies, gemmaGreedyCandidate, gemmaGreedyToken } from "./gemma4-layer.js";
import { loadComputeShader, storageLimit, withGpuErrors } from "./gpu-dispatch.js";

const gpuKvBudget = 1024 ** 3;
const tileRows = 32, tileThreshold = 128;

export function gemmaResidentKvPlan(histories, heads, limits, total) {
    const max = storageLimit(limits);
    const global = histories.filter(({ window }) => !window);
    const pageRows = Math.min(512, Math.floor(max / Math.max(4, ...global.map(({ stride }) => 4 * stride))));
    if (!pageRows) return { capacity: 0 };
    const summary = Math.max(0, ...global.map(({ width }) => (width + 2) * heads * 4));
    const alignment = limits.minStorageBufferOffsetAlignment;
    const partialBytes = Math.ceil(summary / alignment) * alignment;
    let capacity = partialBytes ? Math.min(total, pageRows * Math.max(1, Math.floor(max / partialBytes))) : total;
    for (const { stride, window } of histories) {
        if (window && 4 * stride * window > max) capacity = Math.min(capacity, Math.floor(max / (4 * stride)));
    }
    // The last GPU page can be short. Charge ring rows only up to each layer's window.
    let low = 0, high = capacity;
    while (low < high) {
        const rows = Math.ceil((low + high) / 2);
        const bytes = histories.reduce((sum, { stride, window }) => sum + 4 * stride * Math.min(rows, window || rows), 0);
        if (bytes <= gpuKvBudget) low = rows;
        else high = rows - 1;
    }
    return { capacity: low, pageRows, partialBytes };
}

export async function createGemmaResident(device, cache, pipelines, model, histories, total, signal, onOptimization) {
    const { shape, head } = model, { embedding, hidden, heads, widths, vocab, epsilon } = shape;
    const outputWeight = head.tensor(model.tied ? "token_embd" : "output");
    const tensors = model.layers.flatMap((layer, i) => [
        "attn_q", "attn_k", ...(shape.sliding[i] ? ["attn_v"] : []), "attn_output", "ffn_gate", "ffn_up", "ffn_down",
    ].map((name) => layer.tensor(name)));
    tensors.push(outputWeight);
    if (!tensors.every(({ type }) => type === Q4_0 || type === Q8_0)) {
        onOptimization?.("Paged decode: resident Gemma requires Q4_0 or Q8_0 for every projection and the output head.");
        return null;
    }
    const plans = tensors.map((tensor) => {
        const stride = flashRowBytes(tensor.type, tensor.columns);
        return { tensor, rows: tensor.rows, stride, tile: pipelines.tileRows(stride) };
    });
    const max = storageLimit(device.limits), limit = device.limits.maxComputeWorkgroupsPerDimension;
    const logitsBytes = vocab * 4;
    const candidateGroups = Math.ceil(vocab / 1024), candidateBytes = candidateGroups * 16;
    const compactGreedy = candidateBytes < logitsBytes && candidateGroups <= limit &&
        device.limits.maxComputeInvocationsPerWorkgroup >= 128 && device.limits.maxComputeWorkgroupSizeX >= 128;
    const historyBytes = histories.reduce((bytes, history) => bytes + 4 * history.stride, 0);
    if ((logitsBytes + historyBytes) > max || Math.ceil(Math.max(hidden, embedding) / 128) > limit ||
        plans.some(({ tile }) => tile < 1)) {
        onOptimization?.("Paged decode: the device limits are too small for resident Gemma.");
        return null;
    }
    if (!await cache.useResidentBatch(plans)) {
        const bytes = plans.reduce((sum, { rows, stride }) => sum + rows * stride, 0);
        onOptimization?.(`Paged decode: the GPU cache does not contain all ${weightSize(bytes)} of Gemma projection weights.`);
        return null;
    }
    const { capacity, pageRows, partialBytes } = gemmaResidentKvPlan(histories, heads, device.limits, total);
    if (histories.some(({ end }) => end >= capacity)) {
        onOptimization?.(`Prompt fills the resident Gemma KV limit (${capacity} context tokens); using paged decode.`);
        return null;
    }
    const paged = partialBytes > 0 && capacity > pageRows;
    const tilePageBytes = partialBytes * (pageRows / tileRows);
    const ringScratchBytes = Math.max(0, ...histories.filter(({ window }) => window).map(({ width, window }) =>
        (width + 2) * heads * 4 * Math.ceil(Math.min(window, capacity) / tileRows)));
    const tileScratchBytes = Math.max(ringScratchBytes, Math.ceil(capacity / pageRows) * tilePageBytes);
    const tiled = capacity > tileThreshold && pageRows % tileRows === 0 && tileScratchBytes <= max &&
        histories.every(({ window }) => Math.ceil(Math.min(window || pageRows, capacity) / tileRows) <= limit);

    const storage = GPUBufferUsage.STORAGE, uniform = GPUBufferUsage.UNIFORM;
    const io = GPUBufferUsage.COPY_DST, copy = GPUBufferUsage.COPY_SRC, buffers = new Set();
    const allocate = (size, usage) => {
        const buffer = device.createBuffer({ size, usage });
        buffers.add(buffer);
        return buffer;
    };
    const upload = (data, usage = storage) => {
        const buffer = allocate(data.byteLength, usage | io);
        device.queue.writeBuffer(buffer, 0, data);
        return buffer;
    };
    function destroy() {
        for (const buffer of buffers) buffer.destroy();
        buffers.clear();
    }
    const items = (bindings) => Object.entries(bindings).map(([binding, buffer]) => ({
        binding: Number(binding), resource: { buffer },
    }));
    function bindWork(pipeline, bindings, extra) {
        const entries = items(bindings);
        if (extra) entries.push(extra);
        const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
        return (pass, groups, tiles = 1) => {
            pass.setPipeline(pipeline);
            pass.setBindGroup(0, group);
            pass.dispatchWorkgroups(groups, tiles);
        };
    }
    function work(pipeline, bindings, groups = 1, extra) {
        const dispatch = bindWork(pipeline, bindings, extra);
        return (pass) => dispatch(pass, groups);
    }

    const subgroup = device.features.has("subgroups");
    try {
        return await withGpuErrors(device, "Gemma resident decoder", async () => {
            const [packed, gelu, resident, attention] = await Promise.all([
                subgroup ? loadComputeShader(device, new URL("./gemma4-subgroup.wgsl", import.meta.url)).then((module) =>
                    device.createComputePipelineAsync({ layout: "auto", compute: {
                        module, entryPoint: "gemma_subgroup",
                    } }))
                    : pipelines.packedDecode(),
                pipelines.gelu(),
                loadComputeShader(device, new URL("./gemma4-resident.wgsl", import.meta.url)),
                loadComputeShader(device, new URL("./gemma4-attention.wgsl", import.meta.url)),
            ]);
            const compile = (module, entryPoint, constants) =>
                device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint, constants } });
            const tileConstants = { attention_tile_rows: tileRows };
            const [norm, residual, writeQkv, attend, attendPage, mergePages, ringTiles, pageTiles, mergeTiles, embed, greedyPick] = await Promise.all([
                compile(resident, "gemma_norm"), compile(resident, "gemma_residual"),
                compile(resident, "gemma_write_qkv"), compile(attention, "gemma_attend_resident"),
                paged && !tiled ? compile(attention, "gemma_attend") : null,
                paged && !tiled ? compile(attention, "gemma_merge_pages") : null,
                tiled ? compile(attention, "gemma_attend_ring_tiles", tileConstants) : null,
                tiled ? compile(attention, "gemma_attend_page_tiles", tileConstants) : null,
                tiled ? compile(attention, "gemma_merge_tiles", tileConstants) : null,
                model.tied ? compile(resident, "gemma_embed") : null,
                compactGreedy ? compile(resident, "gemma_greedy_candidates") : null,
            ]);
            const [global, local] = await Promise.all([gemmaFrequencies(model, false), gemmaFrequencies(model, true)]);
            const phases = [global, local].map((frequencies) => ({
                frequencies, data: new Float32Array(2 * frequencies.length),
                buffer: allocate(8 * frequencies.length, storage | io),
            }));
            const x = allocate(embedding * 4, storage | io);
            const embedParams = embed ? allocate(16, uniform | io) : null;
            const embedData = Uint32Array.of(0, outputWeight.type, 0, 0);
            new Float32Array(embedData.buffer)[3] = Math.sqrt(embedding);
            const embedGroups = [];
            const normalized = allocate(embedding * 4, storage), projected = allocate(embedding * 4, storage);
            const qLength = Math.max(...widths) * heads, kvLength = Math.max(...histories.map(({ stride }) => stride / 2));
            const q = allocate(qLength * 4, storage), k = allocate(kvLength * 4, storage), v = allocate(kvLength * 4, storage);
            const query = allocate((qLength + 2) * 4, storage), mix = allocate(qLength * 4, storage);
            const scratchBytes = tiled ? tileScratchBytes : paged ? Math.ceil(capacity / pageRows) * partialBytes : 0;
            const partials = scratchBytes ? allocate(scratchBytes, storage) : null;
            const gate = allocate(hidden * 4, storage), up = allocate(hidden * 4, storage);
            const logits = allocate(logitsBytes, storage | copy);
            const readback = allocate(logitsBytes + historyBytes, GPUBufferUsage.MAP_READ | io);
            const candidates = greedyPick ? allocate(candidateBytes, storage | copy) : null;
            const greedyReadback = candidates ? allocate(candidateBytes + historyBytes, GPUBufferUsage.MAP_READ | io) : null;
            const mask = new Uint32Array(Math.ceil(vocab / 32));
            for (const id of model.suppressed) mask[id >>> 5] |= 1 << (id & 31);
            const pick = greedyPick ? work(greedyPick, { 0: logits, 15: upload(mask), 16: candidates }, candidateGroups) : null;
            const positionBuffer = allocate(16, uniform | io), normalizedParams = upload(Float32Array.of(epsilon, 1, 0, 0), uniform);
            const activate = work(gelu, { 0: up, 2: gate }, Math.ceil(hidden / 128));
            const alignment = Math.max(16, device.limits.minUniformBufferOffsetAlignment), layout = packed.getBindGroupLayout(0);
            let planIndex = 0;
            function project(from, to) {
                const index = planIndex++, { tensor, rows, tile, stride } = plans[index];
                const tiles = Math.ceil(rows / tile), data = new Uint32Array((tiles + 1) * alignment / 4);
                data.set([tensor.columns, stride, tensor.type, 1]);
                for (let i = 0; i < tiles; i++) data.set([0, i * tile, rows, 0], (i + 1) * alignment / 4);
                const params = upload(data, uniform);
                let groups;
                return (pass, weights) => {
                    groups ??= weights[index].map((buffer, i) => device.createBindGroup({ layout, entries: [
                        ...items([buffer, from, to]),
                        { binding: 3, resource: { buffer: params, size: 16 } },
                        { binding: 4, resource: { buffer: params, offset: (i + 1) * alignment, size: 16 } },
                    ] }));
                    pass.setPipeline(packed);
                    for (const [i, group] of groups.entries()) {
                        pass.setBindGroup(0, group);
                        const count = Math.min(tile, rows - i * tile);
                        pass.dispatchWorkgroups(subgroup ? Math.ceil(count / 4) : count);
                    }
                };
            }
            function normalize(pipeline, from, to, scale, params = normalizedParams) {
                return work(pipeline, [from, upload(scale), to, params]);
            }
            const blocks = [];
            let offset = 0;
            for (const [i, layer] of model.layers.entries()) {
                signal?.throwIfAborted();
                const history = histories[i], { width, window, heads: kvHeads, stride } = history, bytes = stride * 4;
                const sliding = shape.sliding[i];
                const qk = new Float32Array(2 * width);
                qk.set(await layer.vector("attn_q_norm"));
                qk.set(await layer.vector("attn_k_norm"), width);
                const scale = upload(qk);
                const params = upload(Uint32Array.of(width, heads, kvHeads, window), uniform);
                const layerParams = upload(Float32Array.of(epsilon, (await layer.vector("layer_output_scale"))[0], 0, 0), uniform);
                const before = [
                    normalize(norm, x, normalized, await layer.vector("attn_norm")),
                    project(normalized, q), project(normalized, k), ...(sliding ? [project(normalized, v)] : []),
                ];
                const after = [
                    project(mix, projected),
                    normalize(residual, projected, x, await layer.vector("post_attention_norm")),
                    normalize(norm, x, normalized, await layer.vector("ffn_norm")),
                    project(normalized, gate), project(normalized, up), activate, project(gate, projected),
                    normalize(residual, projected, x, await layer.vector("post_ffw_norm"), layerParams),
                ];
                const pages = [], readOffset = offset;
                const summaryBytes = (width + 2) * heads * 4;
                const merge = tiled || (!window && paged) ? work(tiled ? mergeTiles : mergePages,
                    { 1: query, 2: mix, 4: partials, 5: upload(Uint32Array.of(width, heads, window ? tileRows : pageRows,
                        (window ? summaryBytes : tiled ? tilePageBytes : partialBytes) / 4), uniform) }, heads) : null;
                let current;
                function makePage(first, rows) {
                    const kv = allocate(rows * bytes, storage | io | copy);
                    const dims = upload(Uint32Array.of(width, heads, kvHeads, first), uniform);
                    const summaryBinding = (offset, size) => ({ binding: 2, resource: { buffer: partials, offset, size } });
                    return { kv, first, rows,
                        write: work(writeQkv, { 3: normalizedParams, 4: q, 5: k, 6: sliding ? v : k, 7: scale,
                            8: phases[+sliding].buffer, 9: query, 10: kv, 11: params, 12: positionBuffer }, heads + 2 * kvHeads),
                        attend: first === 0 ? work(attend, [kv, query, mix, dims], heads) : null,
                        partial: tiled ? bindWork(window ? ringTiles : pageTiles, { 0: kv, 1: query, 3: dims },
                            summaryBinding(pages.length * tilePageBytes, Math.ceil(rows / tileRows) * summaryBytes))
                            : merge ? work(attendPage, { 0: kv, 1: query, 3: dims }, heads,
                                summaryBinding(pages.length * partialBytes, summaryBytes)) : null,
                    };
                }
                function seed({ kv, first, rows }, start, end) {
                    if (end <= start) return;
                    for (const [row, data] of history.range(start, end)) {
                        const slot = (row - first) % rows, tail = Math.min(data.length, (rows - slot) * stride);
                        device.queue.writeBuffer(kv, slot * bytes, data.subarray(0, tail));
                        if (tail < data.length) device.queue.writeBuffer(kv, 0, data.subarray(tail));
                    }
                }
                function prepare(position, move) {
                    if (window) {
                        if (!current || (position >= current.rows && current.rows < window)) {
                            const rows = Math.min(capacity, window, Math.max(kvPageRows, 2 ** Math.ceil(Math.log2(position + 1))));
                            const next = makePage(0, rows);
                            // The ring grows only before its first wrap, so its old rows are contiguous.
                            if (current) move(current.kv, next.kv);
                            else seed(next, Math.max(0, position - rows), position);
                            current = next;
                        }
                    } else {
                        while (pages.length <= Math.floor(position / pageRows)) {
                            const first = pages.length * pageRows, rows = Math.min(pageRows, capacity - first);
                            const page = makePage(first, rows);
                            seed(page, first, Math.min(position, first + rows));
                            pages.push(page);
                        }
                        current = pages.at(-1);
                    }
                }
                prepare(history.end);
                blocks.push({
                    prepare,
                    dispatch(pass, weights, position) {
                        for (const step of before) step(pass, weights);
                        current.write(pass);
                        if (tiled && (position >= tileThreshold || pages.length > 1)) {
                            if (window) current.partial(pass, heads, Math.ceil(Math.min(position + 1, window) / tileRows));
                            else for (const page of pages) {
                                page.partial(pass, heads, Math.ceil(Math.min(position + 1 - page.first, page.rows) / tileRows));
                            }
                            merge(pass);
                        } else if (pages.length > 1) {
                            for (const page of pages) page.partial(pass);
                            merge(pass);
                        } else current.attend(pass);
                        for (const step of after) step(pass, weights);
                    },
                    read(encoder, position, target, prefixBytes) {
                        const slot = window ? position % current.rows : position - current.first;
                        encoder.copyBufferToBuffer(current.kv, slot * bytes, target, prefixBytes + readOffset, bytes);
                    },
                    bytes, offset,
                });
                offset += bytes;
            }
            const finish = [normalize(norm, x, normalized, await head.vector("output_norm")), project(normalized, logits)];
            async function mapFloats(target) {
                await target.mapAsync(GPUMapMode.READ);
                try { return new Float32Array(target.getMappedRange()).slice(); }
                finally { target.unmap(); }
            }
            function validateStep(id, position, steps = 1) {
                if (!Number.isInteger(id) || id < 0 || id >= vocab ||
                    position + steps > capacity || histories.some(({ end }) => end !== position)) {
                    throw new Error("Invalid Gemma resident decoder step.");
                }
            }
            function prepare(position) {
                let growth;
                const replaced = [];
                for (const block of blocks) block.prepare(position, (old, next) => {
                    growth ??= device.createCommandEncoder();
                    growth.copyBufferToBuffer(old, 0, next, 0, old.size);
                    replaced.push(old);
                });
                if (growth) {
                    device.queue.submit([growth.finish()]);
                    for (const old of replaced) {
                        old.destroy();
                        buffers.delete(old);
                    }
                }
                device.queue.writeBuffer(positionBuffer, 0, Uint32Array.of(position, position % pageRows, 0, 0));
                for (const { frequencies, data, buffer } of phases) {
                    for (let i = 0; i < frequencies.length; i++) {
                        const angle = position * frequencies[i];
                        data[i * 2] = Math.cos(angle);
                        data[i * 2 + 1] = Math.sin(angle);
                    }
                    device.queue.writeBuffer(buffer, 0, data);
                }
            }
            function readTied(id, weights) {
                const { tile, stride } = plans.at(-1), index = Math.floor(id / tile);
                embedData[0] = (id % tile) * stride;
                device.queue.writeBuffer(embedParams, 0, embedData);
                return embedGroups[index] ??= work(embed, {
                    2: x, 13: weights.at(-1)[index], 14: embedParams,
                }, Math.ceil(embedding / 128));
            }
            function enqueue(position, weights, readEmbedding, target, score, scoreBytes, offset = 0, reduce) {
                for (let first = 0; first < blocks.length; first += 8) {
                    signal?.throwIfAborted();
                    const end = Math.min(first + 8, blocks.length), last = end === blocks.length;
                    const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
                    if (first === 0) readEmbedding?.(pass);
                    for (let i = first; i < end; i++) blocks[i].dispatch(pass, weights, position);
                    if (last) {
                        for (const step of finish) step(pass, weights);
                        if (score !== logits) pick(pass);
                        reduce?.(pass);
                    }
                    pass.end();
                    for (let i = first; i < end; i++) blocks[i].read(encoder, position, target, offset + scoreBytes);
                    if (last) encoder.copyBufferToBuffer(score, 0, target, offset, scoreBytes);
                    device.queue.submit([encoder.finish()]);
                }
            }
            function appendKv(position, values, start) {
                for (const [i, { bytes, offset }] of blocks.entries()) {
                    const at = start + offset / 4, half = bytes / 8;
                    histories[i].append(position, values.subarray(at, at + half), values.subarray(at + half, at + 2 * half));
                }
            }
            const pickBytes = 16, pairStride = pickBytes + historyBytes;
            const canChain = Boolean(embed && pick && 2 * pairStride <= max);
            let chainState;
            async function createChain() {
                const [select, chainedEmbed] = await Promise.all([
                    compile(resident, "gemma_greedy_chain"), compile(resident, "gemma_embed_chained"),
                ]);
                const { tile, stride, rows } = plans.at(-1), tiles = Math.ceil(rows / tile);
                const choice = allocate(pickBytes, storage | copy);
                const indirect = allocate(tiles * 12, storage | GPUBufferUsage.INDIRECT);
                const params = Uint32Array.of(tile, stride, outputWeight.type, embedData[3]);
                const chain = upload(params, uniform);
                const target = allocate(2 * pairStride, GPUBufferUsage.MAP_READ | io);
                const choose = work(select, { 16: candidates, 17: choice, 18: indirect, 19: chain });
                const layout = chainedEmbed.getBindGroupLayout(0);
                let groups;
                return { choice, target, choose, embed(pass, weights) {
                    groups ??= weights.at(-1).map((buffer) => device.createBindGroup({ layout, entries: items({
                        2: x, 13: buffer, 17: choice, 19: chain,
                    }) }));
                    pass.setPipeline(chainedEmbed);
                    for (const [i, group] of groups.entries()) {
                        pass.setBindGroup(0, group);
                        pass.dispatchWorkgroupsIndirect(indirect, i * 12);
                    }
                } };
            }
            return {
                capacity, destroy,
                kernel: subgroup ? "32-lane subgroups" : "portable single-token",
                preferGreedyPairs: subgroup && canChain,
                stepPair: canChain ? async (id, position, stop) => {
                    validateStep(id, position, 2);
                    const values = await withGpuErrors(device, "Gemma chained greedy step", async () => {
                        chainState ??= await createChain();
                        const { target, choice, choose, embed } = chainState;
                        const submitted = await cache.useResidentBatch(plans, (weights) => {
                            prepare(position);
                            enqueue(position, weights, readTied(id, weights), target, choice, pickBytes, 0, choose);
                            prepare(position + 1);
                            enqueue(position + 1, weights, (pass) => embed(pass, weights), target, choice, pickBytes, pairStride, choose);
                        }, 2);
                        return submitted ? mapFloats(target) : null;
                    });
                    if (!values) return null;
                    signal?.throwIfAborted();
                    const next = [];
                    for (let i = 0; i < 2; i++) {
                        const from = i * pairStride / 4, scores = values.subarray(from, from + 4);
                        const token = gemmaGreedyCandidate(scores, model.shape.softcap);
                        // The GPU picked the raw maximum; verify capped ties before publishing either step.
                        if (token === null) return { retry: true };
                        if (values.subarray(from + 4, from + pairStride / 4).some((value) => !Number.isFinite(value))) {
                            throw new Error("Nonfinite Gemma chained decode result.");
                        }
                        next.push(token);
                        if (stop(token)) break;
                    }
                    for (let i = 0; i < next.length; i++) appendKv(position + i, values, i * pairStride / 4 + 4);
                    return { next };
                } : null,
                async step(id, position, greedy = false) {
                    validateStep(id, position);
                    const row = embed ? null : await gemmaEmbedding(model, id);
                    const compact = greedy && pick;
                    const target = compact ? greedyReadback : readback;
                    const scoreBytes = compact ? candidateBytes : logitsBytes;
                    const values = await withGpuErrors(device, "Gemma resident step", async () => {
                        const submitted = await cache.useResidentBatch(plans, (weights) => {
                            prepare(position);
                            let readEmbedding;
                            if (embed) readEmbedding = readTied(id, weights);
                            else device.queue.writeBuffer(x, 0, row);
                            enqueue(position, weights, readEmbedding, target, compact ? candidates : logits, scoreBytes);
                        });
                        if (!submitted) return null;
                        return mapFloats(target);
                    });
                    if (!values) return null;
                    const scoreLength = scoreBytes / 4;
                    if (values.subarray(greedy ? scoreLength : 0).some((value) => !Number.isFinite(value))) {
                        throw new Error("Nonfinite Gemma resident decode result.");
                    }
                    let next;
                    const scores = values.subarray(0, scoreLength);
                    if (compact) {
                        next = gemmaGreedyCandidate(scores, model.shape.softcap);
                        if (next === null) {
                            const rawScores = await withGpuErrors(device, "Gemma greedy tie readback", async () => {
                                const encoder = device.createCommandEncoder();
                                encoder.copyBufferToBuffer(logits, 0, readback, 0, logitsBytes);
                                device.queue.submit([encoder.finish()]);
                                return mapFloats(readback);
                            });
                            next = gemmaGreedyToken(rawScores.subarray(0, vocab), model);
                        }
                    } else next = greedy ? gemmaGreedyToken(scores, model) : filterGemmaLogits(scores, model);
                    appendKv(position, values, scoreLength);
                    return next;
                },
            };
        });
    } catch (error) {
        destroy();
        throw error;
    }
}
