import { gemmaKvRowBytes, gemmaKvView } from "./gemma4-kv-format.js";
import { flashRowBytes, Q4_0, Q8_0 } from "./flash-kernels.js";
import { filterGemmaLogits, gemmaEmbedding, gemmaFrequencies, gemmaGreedyCandidate, gemmaGreedyToken, gemmaLayerTensors } from "./gemma4-layer.js";
import { gemmaShaders } from "./gemma4-setup.js";
import { storageLimit, withGpuErrors } from "./gpu-dispatch.js";
import { gemmaGlobalPageRows, gemmaGpuKvBudget, gemmaRingRows, uploadGemmaKv } from "./gemma4-prefill.js";
import { decodeTilePlan, decodeTileRows as tileRows, decodeTileReference } from "./gemma4-decode-tiles.js";

export function gemmaResidentKvPlan(histories, heads, limits, total) {
    const max = storageLimit(limits);
    const global = histories.filter(({ window }) => !window);
    const pageRows = Math.min(gemmaGlobalPageRows, Math.floor(max / Math.max(4, ...global.map(gemmaKvRowBytes))));
    if (!pageRows) return { capacity: 0 };
    const summary = Math.max(0, ...global.map(({ width }) => (width + 2) * heads * 4));
    const alignment = limits.minStorageBufferOffsetAlignment;
    const partialBytes = Math.ceil(summary / alignment) * alignment;
    let capacity = partialBytes ? Math.min(total, pageRows * Math.max(1, Math.floor(max / partialBytes))) : total;
    for (const history of histories) {
        const bytes = gemmaKvRowBytes(history);
        if (history.window * bytes > max) capacity = Math.min(capacity, Math.floor(max / bytes));
    }
    // The last GPU page can be short. Charge ring rows only up to each layer's window.
    let low = 0, high = capacity;
    while (low < high) {
        const rows = Math.ceil((low + high) / 2);
        const bytes = histories.reduce((sum, h) => sum + gemmaKvRowBytes(h) * Math.min(rows, h.window || rows), 0);
        if (bytes <= gemmaGpuKvBudget) low = rows;
        else high = rows - 1;
    }
    return { capacity: low, pageRows, partialBytes };
}

// The weight cache already enforces its byte budget, including tile padding. Only
// admit complete layers that are there now. Probe calls do not count as traffic.
export async function planGemmaResident(model, histories, total, limits, cache, tileRows) {
    const { shape, head } = model, max = storageLimit(limits);
    const plans = [];
    let historyBytes = 0, layers = 0, kv;
    if (Math.ceil(Math.max(shape.hidden, shape.embedding) / 128) > limits.maxComputeWorkgroupsPerDimension) return null;

    async function admit(tensors) {
        const batch = [];
        for (const tensor of tensors) {
            if (tensor.type !== Q4_0 && tensor.type !== Q8_0) return false;
            const stride = flashRowBytes(tensor.type, tensor.columns), tile = tileRows(stride);
            if (tile < 1) return false;
            batch.push({ tensor, rows: tensor.rows, stride, tile });
        }
        if (!await cache.useResidentBatch(batch)) return false;
        plans.push(...batch);
        return true;
    }

    for (const [i, layer] of model.layers.entries()) {
        if (histories[i].half && histories[i].width % 4) break;
        const bytes = historyBytes + gemmaKvRowBytes(histories[i]);
        if (bytes + 4 * shape.embedding > max) break;
        const next = gemmaResidentKvPlan(histories.slice(0, i + 1), shape.heads, limits, total);
        if (histories[i].end >= next.capacity || !await admit(gemmaLayerTensors(layer, shape.sliding[i]))) break;
        kv = next;
        historyBytes = bytes;
        layers++;
    }
    if (!layers) return null;
    const full = layers === model.layers.length && historyBytes + 4 * shape.vocab <= max &&
        await admit([head.tensor(model.tied ? "token_embd" : "output")]);
    return { layers, full, plans, historyBytes, ...kv };
}

export async function createGemmaResident(device, cache, pipelines, model, allHistories, total, signal, onOptimization) {
    const { shape, head } = model, { embedding, hidden, heads, widths, vocab, epsilon } = shape;
    const plan = await planGemmaResident(model, allHistories, total, device.limits, cache, pipelines.tileRows);
    const { parameters } = pipelines;
    const profile = pipelines.benchmark?.profiler;
    parameters.checkBudget();
    if (!plan) {
        onOptimization?.("Using paged decode. The first layer needs cached Q4_0/Q8_0 weights and space for GPU KV.");
        return null;
    }
    const { layers, full, plans, historyBytes, capacity, pageRows, partialBytes } = plan;
    // The benchmark can disable just the cached prefix without disabling full decode.
    if (!full && pipelines.benchmark?.variant.partial === false) return null;
    const histories = allHistories.slice(0, layers);
    const max = storageLimit(device.limits), limit = device.limits.maxComputeWorkgroupsPerDimension;
    const outputBytes = (full ? vocab : embedding) * 4;
    const candidateGroups = Math.ceil(vocab / 1024), candidateBytes = candidateGroups * 16;
    const compactGreedy = full && candidateBytes < outputBytes && candidateGroups <= limit &&
        device.limits.maxComputeInvocationsPerWorkgroup >= 128 && device.limits.maxComputeWorkgroupSizeX >= 128;
    const paged = partialBytes > 0 && capacity > pageRows;
    const { threshold, tilePageBytes, tileScratchBytes, tiled } = decodeTilePlan(
        plan, histories, heads, max, limit, pipelines.benchmark?.variant.decodeTileThreshold, device.adapterInfo);
    const earlyTiles = pipelines.benchmark?.earlyTiles;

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
    const fixed = parameters.bind(upload);
    function destroy(error) {
        for (const buffer of buffers) buffer.destroy();
        buffers.clear();
        if (error) parameters.clear(error);
        parameters.checkBudget();
    }
    // A global page may bind a byte range of a larger prefill buffer.
    const items = (bindings) => Object.entries(bindings).map(([binding, resource]) => ({
        binding: Number(binding), resource: resource.buffer ? resource : { buffer: resource },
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
            const { pipeline: compile } = gemmaShaders(device);
            const half = histories[0].half;
            const kvConstants = { kv_half: +half }, tileConstants = { attention_tile_rows: tileRows };
            const [packed, gelu, norm, residual, writeQkv, attend, attendPage, mergePages, ringTiles, pageTiles,
                mergeTiles, embed, greedyPick] = await Promise.all([
                subgroup ? compile("subgroup", "gemma_subgroup") : pipelines.packedDecode(),
                subgroup ? pipelines.gelu() : null,
                compile("resident", "gemma_norm"), compile("resident", "gemma_residual"),
                compile("resident", "gemma_write_qkv", kvConstants), compile("attention", "gemma_attend_resident", kvConstants),
                paged && !tiled ? compile("attention", "gemma_attend", kvConstants) : null,
                paged && !tiled ? compile("attention", "gemma_merge_pages") : null,
                tiled ? compile("attention", "gemma_attend_ring_tiles", { ...tileConstants, ...kvConstants }) : null,
                tiled ? compile("attention", "gemma_attend_page_tiles", { ...tileConstants, ...kvConstants }) : null,
                tiled ? compile("attention", "gemma_merge_tiles", tileConstants) : null,
                full && model.tied ? compile("resident", "gemma_embed") : null,
                compactGreedy ? compile("resident", "gemma_greedy_candidates") : null,
            ]);
            const [global, local] = await Promise.all([gemmaFrequencies(model, false), gemmaFrequencies(model, true)]);
            const phases = [global, local].map((frequencies) => ({
                frequencies, data: new Float32Array(2 * frequencies.length),
                buffer: allocate(8 * frequencies.length, storage | io),
            }));
            const x = allocate(embedding * 4, storage | io | (full ? 0 : copy));
            const embedParams = embed ? allocate(16, uniform | io) : null;
            const embedData = embed ? Uint32Array.of(0, plans.at(-1).tensor.type, 0, 0) : null;
            if (embed) new Float32Array(embedData.buffer)[3] = Math.sqrt(embedding);
            const embedGroups = [];
            const normalized = allocate(embedding * 4, storage), projected = allocate(embedding * 4, storage);
            const qLength = Math.max(...widths) * heads, kvLength = Math.max(...histories.map(({ stride }) => stride / 2));
            const q = allocate(qLength * 4, storage), k = allocate(kvLength * 4, storage), v = allocate(kvLength * 4, storage);
            const query = allocate((qLength + 2) * 4, storage), mix = allocate(qLength * 4, storage);
            const scratchBytes = tiled ? tileScratchBytes : paged ? Math.ceil(capacity / pageRows) * partialBytes : 0;
            const partials = scratchBytes ? allocate(scratchBytes, storage) : null;
            // The portable up projection applies GeGLU in the gate buffer.
            const gate = allocate(hidden * 4, storage), up = subgroup ? allocate(hidden * 4, storage) : gate;
            const output = full ? allocate(outputBytes, storage | copy) : x;
            const readback = allocate(outputBytes + historyBytes, GPUBufferUsage.MAP_READ | io);
            const candidates = greedyPick ? allocate(candidateBytes, storage | copy) : null;
            const greedyReadback = candidates ? allocate(candidateBytes + historyBytes, GPUBufferUsage.MAP_READ | io) : null;
            let pick;
            if (greedyPick) {
                pick = work(greedyPick, { 0: output, 15: fixed.mask(model), 16: candidates }, candidateGroups);
            }
            const positionBuffer = allocate(16, uniform | io);
            const normalizedParams = fixed.uniform(Float32Array.of(epsilon, 1, 0, 0));
            const activate = subgroup ? work(gelu, { 0: up, 2: gate }, Math.ceil(hidden / 128)) : null;
            const alignment = Math.max(16, device.limits.minUniformBufferOffsetAlignment);
            const benchmark = pipelines.benchmark;
            const downKernel = benchmark?.variant.pairedScales ? benchmark.paired : benchmark?.variant.fixedQ4 ? benchmark.fixedQ4 : null;
            const defaultLayout = packed.getBindGroupLayout(0), downLayout = downKernel?.pipeline.getBindGroupLayout(0);
            let planIndex = 0;
            function project(from, to, gated = false, replacement = null) {
                const index = planIndex++, { tensor, rows, tile, stride } = plans[index];
                const tiles = Math.ceil(rows / tile), buffers = replacement?.weights?.get(tensor);
                if (replacement?.weights && buffers?.length !== tiles) throw new Error("Missing paired FFN tiles.");
                const layout = replacement ? downLayout : defaultLayout;
                const pipeline = replacement?.pipeline ?? packed;
                const fourRows = subgroup || !!replacement;
                const params = fixed.table(`decode:${tensor.type}:${tensor.columns}:${stride}:${rows}:${tile}:${+gated}`, () => {
                    const data = new Uint32Array((tiles + 1) * alignment / 4);
                    data.set([tensor.columns, stride, tensor.type, 1]);
                    for (let i = 0; i < tiles; i++) data.set([+gated, i * tile, rows, 0], (i + 1) * alignment / 4);
                    return data;
                });
                let groups;
                return (pass, weights) => {
                    groups ??= (buffers ?? weights[index]).map((buffer, i) => device.createBindGroup({ layout, entries: [
                        ...items([buffer, from, to]),
                        { binding: 3, resource: { buffer: params, size: 16 } },
                        { binding: 4, resource: { buffer: params, offset: (i + 1) * alignment, size: 16 } },
                    ] }));
                    pass.setPipeline(pipeline);
                    if (replacement) benchmark.projection(replacement.projection, groups.length);
                    for (const [i, group] of groups.entries()) {
                        pass.setBindGroup(0, group);
                        const count = Math.min(tile, rows - i * tile);
                        pass.dispatchWorkgroups(fourRows ? Math.ceil(count / 4) : count);
                    }
                };
            }
            function normalize(pipeline, from, to, scale, params = normalizedParams) {
                return work(pipeline, [from, fixed.vector(scale), to, params]);
            }
            const blocks = [];
            const inherited = pipelines.prefillKv?.takeForDecode(histories, capacity, pageRows, buffers);
            const decodeKv = { reusedBytes: 0, uploadedBytes: 0 };
            let offset = 0;
            for (const [i, layer] of model.layers.slice(0, layers).entries()) {
                signal?.throwIfAborted();
                const history = histories[i], { width, window, heads: kvHeads } = history, bytes = gemmaKvRowBytes(history);
                const sliding = shape.sliding[i];
                const [qScale, kScale, [factor], attnScale, postAttn, ffnScale, postFfn] = await Promise.all([
                    layer.vector("attn_q_norm"), layer.vector("attn_k_norm"), layer.vector("layer_output_scale"),
                    layer.vector("attn_norm"), layer.vector("post_attention_norm"), layer.vector("ffn_norm"), layer.vector("post_ffw_norm"),
                ]);
                const scale = fixed.qk(layer, qScale, kScale);
                const params = fixed.uniform(Uint32Array.of(width, heads, kvHeads, window));
                const layerParams = fixed.uniform(Float32Array.of(epsilon, factor, 0, 0));
                const before = [
                    normalize(norm, x, normalized, attnScale),
                    project(normalized, q), project(normalized, k), ...(sliding ? [project(normalized, v)] : []),
                ];
                const after = [
                    project(mix, projected),
                    normalize(residual, projected, x, postAttn),
                    normalize(norm, x, normalized, ffnScale),
                ];
                const gateStep = project(normalized, gate), upStep = project(normalized, up, !subgroup);
                const down = [
                    project(gate, projected, false, downKernel),
                    normalize(residual, projected, x, postFfn, layerParams),
                ];
                const pages = [], readOffset = offset;
                const summaryBytes = (width + 2) * heads * 4;
                const merge = tiled || (!window && paged) ? work(tiled ? mergeTiles : mergePages,
                    { 1: query, 2: mix, 4: partials, 5: fixed.uniform(Uint32Array.of(width, heads, window ? tileRows : pageRows,
                        (window ? summaryBytes : tiled ? tilePageBytes : partialBytes) / 4)) }, heads) : null;
                const slab = inherited?.get(history);
                let current;
                function makePage(first, rows, reuse, growing) {
                    const kv = reuse ? slab.buffer : allocate(rows * bytes, storage | io | copy);
                    const start = reuse ? first * bytes : 0;
                    const binding = { buffer: kv, offset: start, size: rows * bytes };
                    const shape = Uint32Array.of(width, heads, kvHeads, first);
                    // Keep page growth local so a failed step cannot publish a bad buffer.
                    const dims = growing ? upload(shape, uniform) : fixed.uniform(shape);
                    const summaryBinding = (offset, size) => ({ binding: 2, resource: { buffer: partials, offset, size } });
                    return { kv, first, rows, start,
                        write: work(writeQkv, { 3: normalizedParams, 4: q, 5: k, 6: sliding ? v : k, 7: scale,
                            8: phases[+sliding].buffer, 9: query, 10: binding, 11: params, 12: positionBuffer }, heads + 2 * kvHeads),
                        attend: first === 0 ? work(attend, [binding, query, mix, dims], heads) : null,
                        partial: tiled ? bindWork(window ? ringTiles : pageTiles, { 0: binding, 1: query, 3: dims },
                            summaryBinding(pages.length * tilePageBytes, Math.ceil(Math.min(rows, window || rows) / tileRows) * summaryBytes))
                            : merge ? work(attendPage, { 0: binding, 1: query, 3: dims }, heads,
                                summaryBinding(pages.length * partialBytes, summaryBytes)) : null,
                    };
                }
                function seed({ kv, first, rows }, start, end) {
                    if (end <= start) return;
                    const shared = kv === slab?.buffer;
                    if (shared) {
                        const from = Math.max(start, Math.min(end, slab.end));
                        decodeKv.reusedBytes += (from - start) * bytes;
                        start = from;
                    }
                    decodeKv.uploadedBytes += (end - start) * bytes;
                    uploadGemmaKv(device, history, start, end, kv, shared ? slab.rows : rows, shared ? 0 : first);
                }
                function prepare(position, move) {
                    if (window) {
                        if (!current || (position >= current.rows && current.rows < window)) {
                            const reuse = !current && Boolean(slab);
                            const rows = reuse ? slab.rows : gemmaRingRows(position, window, capacity);
                            const next = makePage(0, rows, reuse, Boolean(move));
                            // The ring grows only before its first wrap, so its old rows are contiguous.
                            if (current) move(current.kv, next.kv);
                            else seed(next, Math.max(0, position - window), position);
                            current = next;
                        }
                    } else {
                        while (pages.length <= Math.floor(position / pageRows)) {
                            const first = pages.length * pageRows, rows = Math.min(pageRows, capacity - first);
                            const page = makePage(first, rows, slab && first + rows <= slab.rows, Boolean(move));
                            seed(page, first, Math.min(position, first + rows));
                            pages.push(page);
                        }
                        current = pages.at(-1);
                    }
                }
                prepare(history.end);
                blocks.push({
                    prepare,
                    dispatch(pass, weights, position, encoder) {
                        for (const step of before) step(pass, weights);
                        if (profile) pass = profile.begin(encoder, "attentionKv", pass);
                        current.write(pass);
                        if (tiled && (position >= threshold || pages.length > 1)) {
                            if (window) current.partial(pass, heads, Math.ceil(Math.min(position + 1, window) / tileRows));
                            else for (const page of pages) {
                                page.partial(pass, heads, Math.ceil(Math.min(position + 1 - page.first, page.rows) / tileRows));
                            }
                            merge(pass);
                            // Count positions tiled before the old cutoff once across layers, including both rows in a greedy pair.
                            if (earlyTiles && position < decodeTileReference && pages.length <= 1) earlyTiles.add(position);
                        } else if (pages.length > 1) {
                            for (const page of pages) page.partial(pass);
                            merge(pass);
                        } else current.attend(pass);
                        if (profile) pass = profile.begin(encoder, "attentionOutput", pass);
                        for (const step of after) step(pass, weights);
                        if (profile) pass = profile.begin(encoder, "ffnGate", pass);
                        gateStep(pass, weights);
                        if (profile) pass = profile.begin(encoder, "ffnUp", pass);
                        upStep(pass, weights);
                        activate?.(pass);
                        if (profile) pass = profile.begin(encoder, "ffnDown", pass);
                        for (const step of down) step(pass, weights);
                        return pass;
                    },
                    read(encoder, position, target, prefixBytes) {
                        const slot = window ? position % current.rows : position - current.first;
                        encoder.copyBufferToBuffer(current.kv, current.start + slot * bytes, target, prefixBytes + readOffset, bytes);
                    },
                    bytes, offset,
                });
                offset += bytes;
            }
            const finish = full ? [
                normalize(norm, x, normalized, await head.vector("output_norm")), project(normalized, output),
            ] : [];
            async function mapFloats(target) {
                await target.mapAsync(GPUMapMode.READ);
                try { return new Float32Array(target.getMappedRange().slice(0)); }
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
                // A chained pair encodes two positions before either output reaches the host.
                profile?.position(position);
                for (let first = 0; first < blocks.length; first += 8) {
                    signal?.throwIfAborted();
                    const end = Math.min(first + 8, blocks.length), last = end === blocks.length;
                    const encoder = device.createCommandEncoder();
                    let pass = profile?.begin(encoder, "qkv") ?? encoder.beginComputePass();
                    if (first === 0) readEmbedding?.(pass);
                    for (let i = first; i < end; i++) {
                        if (profile && i !== first) pass = profile.begin(encoder, "qkv", pass);
                        pass = blocks[i].dispatch(pass, weights, position, encoder);
                    }
                    if (last) {
                        if (profile && full) pass = profile.begin(encoder, "vocabulary", pass);
                        for (const step of finish) step(pass, weights);
                        if (score !== output) pick(pass);
                        reduce?.(pass);
                    }
                    pass.end();
                    for (let i = first; i < end; i++) blocks[i].read(encoder, position, target, offset + scoreBytes);
                    if (last) encoder.copyBufferToBuffer(score, 0, target, offset, scoreBytes);
                    device.queue.submit([encoder.finish()]);
                }
            }
            function readKv(values, start) {
                // A pair of valid binary16 values can look like a nonfinite
                // float32. Validate the entire step in its storage format.
                return gemmaKvView(values.buffer, start * 4, historyBytes, half);
            }
            function appendKv(position, rows) {
                for (const [i, { offset }] of blocks.entries()) {
                    const at = offset / rows.BYTES_PER_ELEMENT, n = histories[i].stride / 2;
                    histories[i].append(position, rows.subarray(at, at + n), rows.subarray(at + n, at + 2 * n));
                }
            }
            async function runSingle(id, position, compact) {
                validateStep(id, position);
                const row = embed ? null : await gemmaEmbedding(model, id);
                const target = compact ? greedyReadback : readback;
                const scoreBytes = compact ? candidateBytes : outputBytes;
                return withGpuErrors(device, "Gemma resident step", async () => {
                    const submitted = await cache.useResidentBatch(plans, (weights) => {
                        prepare(position);
                        let readEmbedding;
                        if (embed) readEmbedding = readTied(id, weights);
                        else device.queue.writeBuffer(x, 0, row);
                        enqueue(position, weights, readEmbedding, target, compact ? candidates : output, scoreBytes);
                    });
                    return submitted ? mapFloats(target) : null;
                });
            }
            const kernel = subgroup ? "32-lane subgroups" : "portable single-token";
            if (!full) {
                // Return the unnormalized residual and the new prefix KV rows in one mapping.
                // Keep the host histories untouched until submission and validation succeed.
                return { capacity, destroy, kernel, decodeKv, prefixLayers: layers,
                    async stepPrefix(id, position) {
                        const values = await runSingle(id, position, false);
                        if (!values) return null;
                        signal?.throwIfAborted();
                        if (values.subarray(0, embedding).some((value) => !Number.isFinite(value))) throw new Error("Nonfinite Gemma resident prefix.");
                        appendKv(position, readKv(values, embedding));
                        return values.subarray(0, embedding);
                    },
                };
            }

            const pickBytes = 16, pairStride = pickBytes + historyBytes;
            const canChain = Boolean(embed && pick && 2 * pairStride <= max);
            let chainState;
            async function createChain() {
                const [select, chainedEmbed] = await Promise.all([
                    compile("resident", "gemma_greedy_chain"), compile("resident", "gemma_embed_chained"),
                ]);
                const { tile, stride, rows } = plans.at(-1), tiles = Math.ceil(rows / tile);
                const choice = allocate(pickBytes, storage | copy);
                const indirect = allocate(tiles * 12, storage | GPUBufferUsage.INDIRECT);
                const params = Uint32Array.of(tile, stride, embedData[1], embedData[3]);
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
                capacity, destroy, kernel, decodeKv,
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
                    const next = [], rows = [];
                    for (let i = 0; i < 2; i++) {
                        const from = i * pairStride / 4, scores = values.subarray(from, from + 4);
                        const token = gemmaGreedyCandidate(scores, model.shape.softcap);
                        // The GPU picked the raw maximum; verify capped ties before publishing either step.
                        if (token === null) return { retry: true };
                        rows.push(readKv(values, from + 4));
                        next.push(token);
                        if (stop(token)) break;
                    }
                    for (let i = 0; i < next.length; i++) appendKv(position + i, rows[i]);
                    return { next };
                } : null,
                async step(id, position, greedy = false) {
                    const compact = greedy && pick;
                    const values = await runSingle(id, position, compact);
                    if (!values) return null;
                    const scoreLength = compact ? candidateBytes / 4 : vocab;
                    if (!greedy && values.subarray(0, scoreLength).some((value) => !Number.isFinite(value))) {
                        throw new Error("Nonfinite Gemma resident decode result.");
                    }
                    let next;
                    const scores = values.subarray(0, scoreLength);
                    if (compact) {
                        next = gemmaGreedyCandidate(scores, model.shape.softcap);
                        if (next === null) {
                            const rawScores = await withGpuErrors(device, "Gemma greedy tie readback", async () => {
                                const encoder = device.createCommandEncoder();
                                encoder.copyBufferToBuffer(output, 0, readback, 0, outputBytes);
                                device.queue.submit([encoder.finish()]);
                                return mapFloats(readback);
                            });
                            next = gemmaGreedyToken(rawScores.subarray(0, vocab), model);
                        }
                    } else next = greedy ? gemmaGreedyToken(scores, model) : filterGemmaLogits(scores, model);
                    appendKv(position, readKv(values, scoreLength));
                    return next;
                },
            };
        });
    } catch (error) {
        destroy(error);
        throw error;
    }
}
