import { createGemmaAttention, createGemmaHistory } from "./gemma4-attention.js";
import { generateGemma } from "./gemma4-engine.js";
import { makeGemmaFixture, gemmaScalarProjection } from "./gemma4-fixture.js";
import { bindGemmaCheckpoint, gemmaCheckpointLayout } from "./gemma4-kv.js";
import { encodeGemmaAudio, encodeGemmaImage, loadGemmaMedia } from "./gemma4-media.js";
import { BF16, createFlashKernels, flashRowBytes, Q4_0, Q8_0 } from "./flash-kernels.js";
import { fixtureRandom, packedWeights } from "./flash-fixture.js";
import { loadModel } from "./flash-weights.js";
import { loadGemmaAssistant } from "./gemma4-weights.js";
import { gelu } from "./numeric.js";
import { createGemmaDecoder } from "./gemma4-layer.js";
import { createWeightCache } from "./weight-cache.js";

function scalarAttention(queries, history, ranges) {
    return queries.map((query, r) => {
        const output = new Float32Array(query.length), groups = query.length / history.width / history.heads;
        const data = [...history.range(...ranges[r])].map(([, data]) => data);
        for (let h = 0; h < query.length / history.width; h++) {
            const keys = [], vals = [], start = h * history.width, kv = Math.floor(h / groups) * history.width;
            for (const page of data) for (let i = 0; i < page.length; i += history.stride) {
                let dot = 0;
                for (let j = 0; j < history.width; j++) dot += page[i + kv + j] * query[start + j];
                keys.push(dot);
                const at = i + kv + history.stride / 2;
                vals.push(page.subarray(at, at + history.width));
            }
            const peak = Math.max(...keys), mass = keys.map((x) => Math.exp(x - peak)), sum = mass.reduce((a, b) => a + b, 0);
            for (let j = 0; j < history.width; j++) {
                output[start + j] = vals.reduce((a, v, i) => a + v[j] * mass[i], 0) / sum;
            }
        }
        return output;
    });
}

function maxError(a, b) {
    if (a.length !== b.length || a.some((row, i) => row.length !== b[i].length)) return Infinity;
    return a.reduce((error, row, i) => row.reduce((max, x, j) => Math.max(max, Math.abs(x - b[i][j])), error), 0);
}

// Force short final tiles and shared staging buffers. Vary both the
// projection format and the batch width against an independent CPU result.
async function checkPackedFfn(device, signal) {
    const cache = createWeightCache(device, { gpuLimit: 0, ramLimit: 256 * 1024 }, { signal, streamWindowBytes: 8192 });
    const gpu = await createFlashKernels(device, signal, cache, { gemmaTileLimit: 3072 });
    const random = fixtureRandom();
    function tensor(name, type, columns, rows) {
        const stride = flashRowBytes(type, columns);
        const data = packedWeights({ id: name, type, dims: [columns, rows], stride }, random);
        return { name, type, columns, rows, readRows: async (start, count) =>
            data.slice(start * stride, (start + count) * stride) };
    }
    const inputs = Array.from({ length: 192 }, (_, r) => Float32Array.from({ length: 96 }, (_, i) => Math.cos(i * 0.3 + r)));
    let error = 0;
    // A BF16 up projection forces separate GeGLU even on portable adapters.
    for (const [gateType, upType] of [[Q4_0, Q4_0], [Q8_0, Q8_0], [Q4_0, Q8_0], [Q4_0, BF16]]) {
        const gate = tensor("ffn_gate", gateType, 96, 160), up = tensor("ffn_up", upType, 96, 160);
        const down = tensor("ffn_down", gateType, 160, 96);
        const g = await gemmaScalarProjection(gate, inputs), u = await gemmaScalarProjection(up, inputs);
        const expected = await gemmaScalarProjection(down, g.map((row, i) => row.map((x, j) => gelu(x, true) * u[i][j])));
        gpu.beginGemmaProjections();
        try {
            for (const batch of [1, 8, 9, 16, 33, 36, 37, 95, 128, 156, 192]) {
                const actual = await gpu.gemmaFfn(gate, up, down, inputs.slice(0, batch));
                error = Math.max(error, maxError(actual, expected.slice(0, batch)));
            }
            // Reuse earlier layouts and staging buffers with a different input.
            for (const batch of [1, 9]) {
                const repeated = await gpu.gemmaFfn(gate, up, down, inputs.slice(5, 5 + batch));
                error = Math.max(error, maxError(repeated, expected.slice(5, 5 + batch)));
            }
        } finally { gpu.endGemmaProjections(); }
    }
    const { streamBytes, ramHits } = cache.stats();
    if (!(error < 1e-6) || !streamBytes || !ramHits) throw new Error(`Gemma packed FFN failed streaming or scalar comparison: ${error}.`);
    return `Streamed Q4_0, Q8_0 and mixed BF16 FFNs matched scalar results for aligned and uneven batches from 1 to 192 rows (max error ${error.toExponential(2)}).`;
}

export async function runGemmaProbe(device, signal) {
    const fixture = makeGemmaFixture();
    const model = await loadModel(fixture.file, fixture.shape);
    const assistant = await loadGemmaAssistant(fixture.assistantFile, model, fixture.assistantShape);
    const gpu = await createFlashKernels(device, signal);
    gpu.gemmaAttention = await createGemmaAttention(device, signal);
    const cpu = { gemmaMatvec: gemmaScalarProjection, gemmaAttention: scalarAttention };
    const reports = [];
    // Scale tiles down to exercise several storage offsets and buffer reuses
    // without requiring a multi-megabyte diagnostic model.
    const streamingCache = createWeightCache(device, { gpuLimit: 0, ramLimit: 64 * 1024 },
        { signal, streamWindowBytes: 512 });
    const streaming = await createFlashKernels(device, signal, streamingCache, { gemmaTileLimit: 162 });
    let streamedError = 0, weightBytes = 0;
    for (const [type, name] of [[Q4_0, "Q4_0"], [Q8_0, "Q8_0"]]) {
        const columns = 96, rows = 23, stride = flashRowBytes(type, columns);
        const data = packedWeights({ id: "weight", type, dims: [columns, rows], stride }, fixtureRandom());
        const tensor = { type, columns, rows, readRows: async (start, count) => data.slice(start * stride, (start + count) * stride) };
        const input = Array.from({ length: 9 }, (_, r) => Float32Array.from({ length: columns }, (_, i) => Math.sin(r + i)));
        const single = await gpu.gemmaMatvec(tensor, input.slice(0, 1));
        const batch = await gpu.gemmaMatvec(tensor, input);
        const reference = await gemmaScalarProjection(tensor, input);
        const error = Math.max(maxError(single, reference.slice(0, 1)), maxError(batch, reference));
        if (!(error < 1e-6)) throw new Error(`Gemma packed ${name} projection differs from the scalar result: ${error}.`);
        reports.push(`Gemma packed ${name} matched scalar projections for decode and batched rows (max error ${error.toExponential(2)}).`);

        const streamedBatch = await streaming.gemmaMatvec(tensor, input);
        const streamedSingle = await streaming.gemmaMatvec(tensor, input.slice(0, 1));
        streamedError = Math.max(streamedError, maxError(streamedBatch, reference), maxError(streamedSingle, reference.slice(0, 1)));
        weightBytes += data.byteLength;
    }
    const traffic = streamingCache.stats();
    if (!(streamedError < 1e-6) || traffic.streamBytes !== 2 * weightBytes || traffic.ramHits !== weightBytes ||
        traffic.fileBytes !== weightBytes || traffic.gpuBytes) throw new Error("Incorrect Gemma weight streaming output or traffic.");
    reports.push(`Streamed Q4_0 and Q8_0 from file and RAM across ${traffic.streamWindows} windows ` +
        `with scalar agreement (max error ${streamedError.toExponential(2)}).`);
    const [gate, up, down] = ["ffn_gate", "ffn_up", "ffn_down"].map((name) => model.layers[0].tensor(name));
    const inputs = Array.from({ length: 5 }, (_, j) => Float32Array.from({ length: model.shape.embedding }, (_, i) => Math.cos(j + i * 0.3)));
    const gates = await gemmaScalarProjection(gate, inputs), ups = await gemmaScalarProjection(up, inputs);
    const intermediate = gates.map((g, r) => g.map((v, i) => gelu(v, true) * ups[r][i]));
    const ffnError = maxError(await gpu.gemmaFfn(gate, up, down, inputs), await gemmaScalarProjection(down, intermediate));
    if (!(ffnError < 1e-6)) throw new Error(`Gemma GPU feed-forward differs from the scalar result: ${ffnError}.`);
    reports.push(`GPU feed-forward matched the scalar gated activation (max error ${ffnError.toExponential(2)}).`);
    reports.push(await checkPackedFfn(device, signal));
    const qkv = ["attn_q", "attn_k", "attn_v"].map((name) => model.layers[0].tensor(name));
    const grouped = await gpu.gemmaQkv(qkv, inputs);
    const qkvError = Math.max(...await Promise.all(qkv.map(async (tensor, i) =>
        maxError(grouped[i], await gemmaScalarProjection(tensor, inputs)))));
    if (!(qkvError < 1e-6)) throw new Error(`Gemma grouped QKV differs from scalar projections: ${qkvError}.`);
    reports.push(`Grouped QKV matched scalar projections (max error ${qkvError.toExponential(2)}).`);
    const cache = createWeightCache(device, { gpuLimit: 4 * 1024 * 1024, ramLimit: 0 }, { signal });
    const cached = await createFlashKernels(device, signal, cache);
    cached.gemmaAttention = gpu.gemmaAttention;
    // This window forces ring growth, a new global page, and a wrap on adjacent steps.
    const extended = { ...model, shape: { ...model.shape, window: 513 } };
    const baseDecoder = createGemmaDecoder(cpu, extended), cachedDecoder = createGemmaDecoder(cached, extended);
    async function decode(decoder, id, pos) {
        let rows = [await decoder.begin(id)];
        for (const [i, layer] of model.layers.entries()) rows = await decoder.block(layer, rows, i, [pos]);
        decoder.commit(pos + 1);
        return (await decoder.logits(await decoder.features(rows)))[0];
    }
    const ids = [model.specialIds[0], ...Array.from({ length: 11 }, (_, i) => 16 + 17 * i)];
    for (let i = 0; i < 5; i++) {
        await decode(baseDecoder, ids[i], i);
        await decode(cachedDecoder, ids[i], i);
    }
    let fusedLayers = 0, fullLayers = 0, fusedError = 0;
    const fused = createGemmaDecoder({ ...cached, async gemmaPrefillAttention(...args) {
        const result = await cached.gemmaPrefillAttention(...args);
        if (result) fusedLayers++;
        return result;
    }, async gemmaPrefillLayer(...args) {
        // Compare attention-only on the first batch and the full layer on its continuation.
        if (args[2].history.end === 0) return null;
        const result = await cached.gemmaPrefillLayer(...args);
        if (result) fullLayers++;
        return result;
    } }, model);
    const host = createGemmaDecoder(gpu, model);
    const acrossLayers = createGemmaDecoder(cached, model);
    let crossLayerError = 0;
    // A 20-row ring wraps inside the second and fourth batches. Keep the two
    // decoders separate even when they visit the same weights and positions.
    const batches = [[0, 9], [9, 13], [22, 11], [33, 8]];
    let prefillKv;
    cached.beginGemmaPrefill(41, 13);
    try {
        for (const [first, count] of batches) {
            const positions = Array.from({ length: count }, (_, i) => first + i);
            let expected = await Promise.all(positions.map((i) => host.begin(ids[i % ids.length])));
            const group = await acrossLayers.prefillGroup(expected, 0, positions);
            if (group?.count !== model.layers.length) throw new Error("Gemma fixture did not chain both resident layers.");
            let actual = expected;
            for (const [index, layer] of model.layers.entries()) {
                expected = await host.block(layer, expected, index, positions);
                actual = await fused.block(layer, actual, index, positions, undefined, true);
                const span = (decoder) => [...decoder.histories[index].range(first, first + count)].map(([, values]) => values);
                fusedError = Math.max(fusedError, maxError(actual, expected), maxError(span(fused), span(host)));
                crossLayerError = Math.max(crossLayerError, maxError(span(acrossLayers), span(host)));
            }
            crossLayerError = Math.max(crossLayerError, maxError(group.rows, expected));
            host.commit(first + count);
            fused.commit(first + count);
            acrossLayers.commit(first + count);
        }
    } finally { prefillKv = cached.releaseGemmaPrefillScratch(); }
    const reused = batches.reduce((bytes, [first]) => bytes + host.histories.reduce((sum, h) =>
        sum + Math.min(first, h.window ? h.window - 1 : first) * h.stride * 4, 0), 0);
    if (prefillKv.uploadedBytes || prefillKv.reusedBytes !== 2 * reused) {
        throw new Error("Fused Gemma prefill re-uploaded KV or failed to retain all eligible histories.");
    }
    if (fusedLayers !== model.layers.length || fullLayers !== (batches.length - 1) * model.layers.length || !(fusedError < 2e-5)) {
        throw new Error(`Resident prefill output or new KV differs from the host path: ${fusedError}, ${fusedLayers} attention-only and ${fullLayers} full layers.`);
    }
    const global = model.shape.sliding.indexOf(false), globalLayer = model.layers[global], history = host.histories[global];
    const oversizedHistory = { ...history, end: 100_000_000, range() { throw new Error("Oversized history was accessed."); } };
    const tensors = ["attn_q", "attn_k", "attn_output"].map((name) => globalLayer.tensor(name));
    const inputsForFallback = Array.from({ length: 8 }, () => new Float32Array(model.shape.embedding));
    if (await cached.gemmaPrefillAttention(tensors, inputsForFallback, { history: oversizedHistory }) !== null) {
        throw new Error("Resident prefill did not defer an oversized history to the host path.");
    }
    reports.push(`Resident prefill full layers, attention fallback and KV matched the sliding and global host paths (max error ${fusedError.toExponential(2)}).`);
    if (!(crossLayerError < 2e-5)) throw new Error(`Chained Gemma layers changed output or KV: ${crossLayerError}.`);
    reports.push(`Chained Gemma layers matched host activations and KV across four batches and two ring wraps (max error ${crossLayerError.toExponential(2)}).`);
    reports.push(`Fused prefill reused ${prefillKv.reusedBytes} bytes of KV with no history uploads.`);
    const prefix = 510;
    for (let position = 5; position < prefix; position++) {
        for (const [i, history] of baseDecoder.histories.entries()) {
            const keys = Float32Array.from({ length: history.stride / 2 }, (_, j) => Math.sin(position * 0.31 + j));
            const values = Float32Array.from(keys, (_, j) => Math.cos(position * 0.17 + j) +
                (!history.window && position < 128 ? 3 : 0));
            history.append(position, keys, values);
            cachedDecoder.histories[i].append(position, keys, values);
        }
    }
    baseDecoder.commit(prefix);
    cachedDecoder.commit(prefix);
    const residentModel = { ...extended, head: { ...model.head, vector(name, row) {
        if (name === "token_embd") throw new Error("Resident tied embedding was read from the host.");
        return model.head.vector(name, row);
    } } };
    async function activateResident() {
        const decoder = await cached.gemmaResident(residentModel, cachedDecoder.histories, 10_000);
        if (!decoder) throw new Error("Gemma fixture did not activate the resident GPU path with a long reply budget.");
        return decoder;
    }
    // Restore a nonzero prefix, cross a global page boundary and wrap the
    // sliding ring inside prefill. The final row is intentionally unfused.
    const handoffModel = { ...model, context: 1024 };
    const source = createGemmaDecoder(cached, handoffModel), referenceDecoder = createGemmaDecoder(cpu, handoffModel);
    for (const [i, history] of source.histories.entries()) {
        const first = history.window ? prefix - history.window : 0;
        const values = new Float32Array((prefix - first) * history.stride);
        for (const [pos, page] of baseDecoder.histories[i].range(first, prefix)) values.set(page, (pos - first) * history.stride);
        history.restore(first, values, prefix);
        referenceDecoder.histories[i].restore(first, values, prefix);
    }
    const batch = 13, last = prefix + batch, total = last + 8;
    const positions = Array.from({ length: batch }, (_, i) => prefix + i);
    const rows = await Promise.all(positions.map((i) => source.begin(ids[i % ids.length])));
    let handed, handoffError = 0;
    cached.beginGemmaPrefill(last + 1, batch, { decodeTotal: total });
    try {
        const group = await source.prefillGroup(rows, 0, positions);
        if (group?.count !== 2) throw new Error("Missing fused prefill for Gemma KV handoff.");
        source.commit(last);
        for (const pos of positions) await decode(referenceDecoder, ids[pos % ids.length], pos);
        await decode(source, ids[1], last);
        await decode(referenceDecoder, ids[1], last);
        cached.releaseGemmaPrefillScratch(true);
        handed = await cached.gemmaResident(handoffModel, source.histories, total);
        const rowBytes = source.histories[0].stride * 4;
        if (handed?.decodeKv.reusedBytes !== (last + model.shape.window - 1) * rowBytes ||
            handed.decodeKv.uploadedBytes !== 2 * rowBytes) throw new Error("Unexpected Gemma KV handoff traffic.");
        for (let pos = last + 1; pos < last + 4; pos++) {
            const id = ids[pos % ids.length];
            const actual = await handed.step(id, pos), expected = await decode(referenceDecoder, id, pos);
            source.commit(pos + 1);
            for (let j = 0; j < expected.length; j++) {
                if (expected[j] !== actual[j]) handoffError = Math.max(handoffError, Math.abs(actual[j] - expected[j]));
            }
            for (const [i, history] of source.histories.entries()) {
                const span = (h) => [...h.range(pos, pos + 1)].map(([, values]) => values);
                handoffError = Math.max(handoffError, maxError(span(history), span(referenceDecoder.histories[i])));
            }
        }
        if (!(handoffError < 2e-5)) throw new Error(`Gemma KV handoff changed logits or KV: ${handoffError}.`);
        reports.push(`GPU KV handoff crossed a page and ring wrap, uploaded only the final row per layer ` +
            `and matched scalar logits and KV (max error ${handoffError.toExponential(2)}).`);
    } finally {
        cached.releaseGemmaPrefillScratch();
        handed?.destroy();
    }
    // Populate both sides from the same rounded prefix. Check packed KV
    // through fused prefill, a global page crossing and paired readback.
    const compact = createGemmaDecoder(cached, handoffModel, undefined, true);
    const compactCpu = createGemmaDecoder(cpu, handoffModel, undefined, true);
    for (const [i, h] of compact.histories.entries()) {
        const first = h.window ? prefix - h.window : 0;
        const values = new Float32Array((prefix - first) * h.stride);
        for (const [pos, page] of baseDecoder.histories[i].range(first, prefix)) values.set(page, (pos - first) * h.stride);
        h.restore(first, values, prefix);
        compactCpu.histories[i].restore(first, values, prefix);
    }
    cached.beginGemmaPrefill(last, batch, { decodeTotal: total });
    let packedState;
    try {
        if ((await compact.prefillGroup(rows, 0, positions))?.count !== 2) throw new Error("Missing FP16 KV prefill.");
        compact.commit(last);
        for (const pos of positions) await decode(compactCpu, ids[pos % ids.length], pos);
        cached.releaseGemmaPrefillScratch(true);
        packedState = await cached.gemmaResident(handoffModel, compact.histories, total);
        if (!packedState?.decodeKv.reusedBytes || packedState.decodeKv.uploadedBytes) throw new Error("Missing FP16 KV handoff.");
        const actual = await packedState.step(ids[1], last), expected = await decode(compactCpu, ids[1], last);
        compact.commit(last + 1);
        let error = 0;
        for (const [i, value] of actual.entries()) if (value !== expected[i]) error = Math.max(error, Math.abs(value - expected[i]));
        const pair = await packedState.stepPair(ids[2], last + 1, () => false);
        if (pair?.next?.length !== 2) throw new Error("Missing paired FP16 KV readback.");
        compact.commit(last + 3);
        for (let i = 0; i < 2; i++) {
            const scores = await decode(compactCpu, i ? pair.next[0] : ids[2], last + i + 1);
            if (pair.next[i] !== scores.indexOf(Math.max(...scores))) throw new Error("FP16 KV changed paired token IDs.");
        }
        for (const [i, h] of compact.histories.entries()) {
            const recent = (history) => [...history.range(last, last + 3)].map(([, values]) => values);
            error = Math.max(error, maxError(recent(h), recent(compactCpu.histories[i])));
        }
        if (!(error < 0.01)) throw new Error(`FP16 KV differs from scalar logits or rows: ${error}.`);
        reports.push(`FP16 GPU KV handoff and paired decode matched the rounded scalar path (max error ${error.toExponential(2)}).`);
    } finally {
        cached.releaseGemmaPrefillScratch();
        packedState?.destroy();
    }
    let resident = await activateResident();
    let residentError = 0;
    const compare = (actual, expected) => {
        for (let j = 0; j < expected.length; j++) {
            if (expected[j] === -Infinity && actual[j] === -Infinity) continue;
            residentError = Math.max(residentError, Math.abs(actual[j] - expected[j]));
        }
    };
    try {
        const paired = await resident.stepPair(ids[5], prefix, () => false);
        const greedy = (row) => row.indexOf(Math.max(...row));
        if (paired?.next?.length !== 2 ||
            paired.next[0] !== greedy(await decode(baseDecoder, ids[5], prefix)) ||
            paired.next[1] !== greedy(await decode(baseDecoder, paired.next[0], prefix + 1))) {
            throw new Error("Greedy GPU pairing changed the prediction across global KV page growth.");
        }
        cachedDecoder.commit(prefix + 2);
        const stop = await resident.stepPair(ids[7], prefix + 2, () => true);
        if (stop?.next?.length !== 1 || stop.next[0] !== greedy(await decode(baseDecoder, ids[7], prefix + 2)) ||
            cachedDecoder.histories.some(({ end }) => end !== prefix + 3)) {
            throw new Error("Greedy GPU pairing committed a token after a stop.");
        }
        cachedDecoder.commit(prefix + 3);
        resident.destroy();
        const previous = cached.gemmaSetupStats();
        resident = await activateResident();
        const warm = cached.gemmaSetupStats();
        if (!previous.bytes || warm.reusedBytes <= previous.reusedBytes) {
            throw new Error("Gemma resident reload did not reuse cached GPU parameters.");
        }
        for (let i = 8; i < ids.length - 1; i++) {
            const position = prefix + i - 5;
            if (position === 515) {
                resident.destroy();
                resident = await activateResident();
            }
            const greedy = i % 2 === 0;
            const row = await resident.step(ids[i], position, greedy);
            if (row === null) throw new Error("Gemma resident decoder paused unexpectedly.");
            cachedDecoder.commit(position + 1);
            const expected = await decode(baseDecoder, ids[i], position);
            if (greedy) {
                if (row !== expected.indexOf(Math.max(...expected))) throw new Error("Resident greedy candidates changed the selected token.");
            } else compare(row, expected);
        }
        cache.releaseGpu();
        const resumed = acrossLayers.histories[0].end;
        const positions = Array.from({ length: 8 }, (_, j) => resumed + j);
        if (await acrossLayers.prefillGroup(inputsForFallback, 0, positions) !== null ||
            acrossLayers.histories.some(({ end }) => end !== resumed)) {
            throw new Error("Gemma layer group modified the host prefix after weight eviction.");
        }
        const i = ids.length - 1, position = prefix + i - 5;
        if (await resident.step(ids[i], position) !== null) {
            throw new Error("Gemma resident weights stayed active after eviction.");
        }
        compare(await decode(cachedDecoder, ids[i], position), await decode(baseDecoder, ids[i], position));
    } finally {
        resident.destroy();
    }
    if (cached.gemmaSetupStats().bytes) throw new Error("GPU parameters survived weight cache eviction and decoder teardown.");
    reports.push("Gemma reused immutable GPU parameters on reload and released them after weight eviction.");
    if (!(residentError < 2e-5)) throw new Error(`Gemma resident decode or eviction fallback changed logits: ${residentError}.`);
    reports.push(`Resident KV ring growth, wrap, reload, global pages and eviction fallback (${resident.kernel}) ` +
        `matched scalar logits (max error ${residentError.toExponential(2)}).`);
    reports.push("Two greedy GPU steps matched the scalar path across page growth and stopped without committing the next KV row.");
    for (const half of [false, true]) {
        const h = createGemmaHistory(8, 2, 0, half);
        for (let i = 0; i < 1313; i++) {
            h.append(i, Float32Array.from({ length: 16 }, (_, j) => Math.sin(i * Math.E + j)),
                Float32Array.from({ length: 16 }, (_, j) => Math.cos(i * Math.PI + j)));
        }
        const queries = Array.from({ length: 16 }, (_, row) => Float32Array.from({ length: 32 }, (_, i) => Math.cos(i * 0.5 + row)));
        const spans = [[5, 1160], [127, 139], [1200, 1313], [0, 1], [3, 5], [255, 258], [510, 514], [1280, 1313]];
        const ranges = [...spans, ...spans], expected = scalarAttention(queries, h, ranges);
        const error = Math.max(
            maxError(await gpu.gemmaAttention(queries.slice(0, 1), h, spans.slice(0, 1)), expected.slice(0, 1)),
            maxError(await gpu.gemmaAttention(queries.slice(0, 8), h, spans), expected.slice(0, 8)),
            maxError(await gpu.gemmaAttention(queries, h, ranges), expected));
        const tile = await gpu.gemmaQueryTile(half);
        if (tile) {
            let tiledError = 0;
            for (const n of [11, 16]) {
                const actual = await gpu.gemmaAttention(queries.slice(0, n), h, ranges.slice(0, n), false, tile);
                tiledError = Math.max(tiledError, maxError(actual, expected.slice(0, n)));
            }
            if (!(tiledError < 2e-6)) throw new Error(`Four-query paged attention differs from scalar softmax: ${tiledError}.`);
            reports.push(`FP${half ? 16 : 32} four-query attention matched masked pages and uneven tails.`);
        }
        if (!(error < 2e-6)) throw new Error(`Gemma paged GQA differs from a full scalar softmax: ${error}.`);
        reports.push(`FP${half ? 16 : 32} paged attention matched scalar softmax across partial, masked and multi-batch pages (max error ${error.toExponential(2)}).`);
    }

    const projector = await loadGemmaMedia(fixture.mediaFile, true, true, fixture.mediaShape);
    const mediaWith = async (kernels) => [
        { kind: "image", rows: await encodeGemmaImage(kernels, projector, fixture.image, { budget: 2, signal }) },
        { kind: "video", timestamp: 62.5, rows: await encodeGemmaImage(kernels, projector, fixture.image, { budget: 2, signal }) },
        { kind: "audio", rows: await encodeGemmaAudio(kernels, projector, fixture.audio, signal) },
    ];
    const media = await mediaWith(gpu), scalarMedia = await mediaWith(cpu);
    const mediaError = Math.max(...media.map(({ rows }, i) => maxError(rows, scalarMedia[i].rows)));
    if (media.some(({ rows }) => rows.length !== 2) || !(mediaError < 2e-5)) {
        throw new Error(`Gemma unified media embeddings differ from the scalar projection: ${mediaError}.`);
    }
    reports.push(`Image, video frame, and audio projection matched scalar values (max error ${mediaError.toExponential(2)}).`);

    async function run(kernels, options = {}) {
        const tokenIds = [], reports = [];
        const result = await generateGemma(kernels, model, {
            messages: [{ role: "user", content: "hello hello\n\nhello" }], maxTokens: 5, signal,
            onToken: ({ id }) => { if (id !== undefined) tokenIds.push(id); },
            onCheckpoint: (note) => reports.push(note),
            ...options,
        });
        return { ...result, tokenIds: tokenIds.join(","), reports };
    }
    const plain = await run(gpu, { gemmaMedia: media }), scalar = await run(cpu, { gemmaMedia: scalarMedia });
    if (!plain.generated || plain.tokenIds !== scalar.tokenIds || plain.promptTokens !== scalar.promptTokens) {
        throw new Error("Gemma WebGPU multimodal generation differed from scalar generation.");
    }
    const promptCache = {};
    await run(gpu, { promptCache });
    const followUp = [{ role: "user", content: "hello hello\n\nhello" }, { role: "assistant", content: "hello" },
        { role: "user", content: "hello again" }];
    const cold = await run(gpu, { messages: followUp });
    const warm = await run(gpu, { messages: followUp, promptCache });
    const repeated = await run(gpu, { messages: followUp, promptCache });
    if (!warm.reusedPromptTokens || warm.reusedPromptTokens >= warm.promptTokens ||
        repeated.reusedPromptTokens !== repeated.promptTokens ||
        warm.tokenIds !== cold.tokenIds || repeated.tokenIds !== cold.tokenIds) {
        throw new Error("Gemma in-memory KV reuse differed from a cold text turn.");
    }
    reports.push("Gemma partial and exact in-memory KV prefixes preserved greedy tokens.");
    const output = model.head.tensor("token_embd"), draftHead = assistant.head.tensor("token_embd");
    // Only the first layer fits. Start beyond the tiled attention threshold and wrap its ring.
    const smallCache = createWeightCache(device, { gpuLimit: 6 * 1024, ramLimit: 0 }, { signal });
    const partial = await createFlashKernels(device, signal, smallCache);
    partial.gemmaAttention = gpu.gemmaAttention;
    const longPrompt = [{ role: "user", content: "hello ".repeat(52) }];
    async function capture(kernels, gemmaPagedFusion = false, gemmaFourQuery = false) {
        const scores = [], promptCache = {};
        const result = await run({ ...kernels, async gemmaMatvec(tensor, rows) {
            const out = await kernels.gemmaMatvec(tensor, rows);
            if (tensor === output) scores.push(out[0].slice());
            return out;
        } }, { messages: longPrompt, promptCache, gemmaPagedFusion, gemmaFourQuery });
        const kv = promptCache.prefix.decoder.histories.flatMap((h) =>
            [...h.range(result.promptTokens, h.end)].map(([, values]) => values));
        return { result, scores, kv, promptCache };
    }
    const reference = await capture(cpu), hybrid = await capture(partial);
    const partialError = Math.max(maxError(hybrid.scores, reference.scores), maxError(hybrid.kv, reference.kv));
    if (!hybrid.result.decodeKv?.reusedBytes || hybrid.result.partialLayers !== 1 || hybrid.result.partialSteps !== 4 ||
        hybrid.result.tokenIds !== reference.result.tokenIds || !(partialError < 2e-5)) {
        throw new Error(`Partial Gemma decode changed tokens, scores or KV (max error ${partialError}).`);
    }
    const tiled = await capture(partial, false, true);
    const tileError = Math.max(maxError(tiled.scores, hybrid.scores), maxError(tiled.kv, hybrid.kv));
    if (tiled.result.tokenIds !== hybrid.result.tokenIds || !(tileError < 2e-5)) {
        throw new Error(`Four-query Gemma prefill changed scores, tokens or KV: ${tileError}.`);
    }
    reports.push(tiled.result.fourQueryBatches
        ? `Four-query prefill matched partial decode scores, tokens and KV (max error ${tileError.toExponential(2)}).`
        : "Four-query prefill unavailable on this adapter.");
    const paged = await capture(partial, true);
    const fusionError = Math.max(maxError(paged.scores, reference.scores), maxError(paged.kv, reference.kv));
    if (paged.result.partialLayers !== 1 || !(paged.result.pagedFusions > paged.result.partialSteps) ||
        paged.result.tokenIds !== reference.result.tokenIds || !(fusionError < 2e-5)) {
        throw new Error(`Paged Gemma fusion changed tokens, scores or KV (max error ${fusionError}).`);
    }
    reports.push(`Paged Gemma fusion matched scalar logits and KV (max error ${fusionError.toExponential(2)}).`);
    const sampling = { messages: longPrompt, temperature: 0.7, random: () => 0.4 };
    const sampled = await run(cpu, sampling);
    const evicted = await run(partial, { ...sampling, promptCache: hybrid.promptCache,
        onProgress({ stage, current }) {
            if (stage === "resident" && current === 3) smallCache.releaseGpu();
        } });
    if (evicted.reusedPromptTokens !== evicted.promptTokens || evicted.partialSteps !== 1 ||
        evicted.tokenIds !== sampled.tokenIds || evicted.reason !== sampled.reason) {
        throw new Error("Partial Gemma decode changed sampled tokens after rewind and GPU weight eviction.");
    }
    reports.push(`Partial Gemma decode matched scalar logits and KV (max error ${partialError.toExponential(2)}) ` +
        "and preserved sampled tokens after prompt reuse and eviction.");
    const targetId = [model.tokens.indexOf("!"), model.tokens.indexOf("?")], omit = model.specialIds[1];
    function scripted(accepts) {
        let n = 0;
        const matvec = gpu.gemmaMatvec;
        const pick = (id) => Float32Array.from({ length: model.shape.vocab }, (_, i) => i === id ? 10 : -10);
        return { ...gpu, async gemmaMatvec(tensor, rows) {
            if (tensor === output) return rows.map((_, i) => pick(i && n === 3 && accepts ? omit : targetId[0]));
            if (tensor === draftHead) {
                await matvec(tensor, rows);
                return [pick(n++ === 0 && !accepts ? targetId[1] : targetId[0])];
            }
            return matvec(tensor, rows);
        } };
    }
    const base = await run(scripted(true), { temperature: 0.7, random: () => 0.4 });
    const greedy = await run(scripted(true), { assistant, temperature: 0.7, random: () => 0.4 });
    const rebound = await run(scripted(false), { assistant, temperature: 0.7, random: () => 0.4 });
    if (base.tokenIds !== greedy.tokenIds || base.tokenIds !== rebound.tokenIds ||
        !greedy.mtp.accepted || !rebound.mtp.rollbacks || !rebound.mtp.accepted) {
        throw new Error("Gemma assistant did not preserve output through both acceptance and rejection.");
    }
    reports.push(`Gemma assistant accepted ${greedy.mtp.accepted} proposals; rejecting a wrong proposal preserved sampled output.`);
    const root = await navigator.storage.getDirectory(), name = `gemma4-self-test-${crypto.randomUUID()}`;
    const directory = await root.getDirectoryHandle(name, { create: true });
    try {
        const checkpoint = bindGemmaCheckpoint(directory, new Uint8Array(32).fill(42), signal);
        const saved = await run(gpu, { checkpoint }), restored = await run(gpu, { checkpoint });
        if (saved.tokenIds !== restored.tokenIds || !saved.reports[0]?.startsWith("Saved") || !restored.reports[0]?.startsWith("Reused")) {
            throw new Error("Gemma disk KV round trip changed generation or did not restore.");
        }
        reports.push(restored.reports[0]);
        const limit = gemmaCheckpointLayout(model, 17, true).size;
        const compactCheckpoint = bindGemmaCheckpoint(directory, new Uint8Array(32).fill(42), signal, { prefix: true, limit });
        const options = { checkpoint: compactCheckpoint, gemmaHalfKv: true };
        const before = await run(gpu, options);
        let resumed;
        const after = await run(gpu, { ...options, onPrefillStart: (n) => resumed = n });
        if (resumed !== 17 || before.tokenIds !== after.tokenIds) throw new Error("FP16 checkpoint prefix restore failed.");
        reports.push("FP16 disk KV restored a 17-token prefix and preserved greedy output.");
    } finally {
        await root.removeEntry(name, { recursive: true });
    }
    return reports;
}
