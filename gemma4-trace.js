// Optional DevTools experiment. No model files or chat state are used.
import { createFlashKernels } from "./flash-kernels.js";
import { loadModel } from "./flash-weights.js";
import { createGemmaAttention } from "./gemma4-attention.js";
import { generateGemma } from "./gemma4-engine.js";
import { makeGemmaFixture } from "./gemma4-fixture.js";
import { createWeightCache } from "./weight-cache.js";

export async function traceGemma({ half = false, fullDepth = false, comparePrefill = false,
    compareHandoff = false, measureRope = false, compareChunks = false } = {}) {
    if ([comparePrefill, compareHandoff, measureRope, compareChunks].filter(Boolean).length > 1) {
        throw new Error("Choose one Gemma trace comparison at a time.");
    }
    if (measureRope) fullDepth = true;
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error("A WebGPU adapter is required.");
    const { file, shape } = makeGemmaFixture({ fullDepth });
    const model = await loadModel(file, shape);
    // Keep the experiment on the portable kernel even on subgroup-capable devices.
    const device = await adapter.requestDevice();
    try {
        // Count only this disposable device's submit and map calls. Add no queue fences.
        let phase;
        const submit = device.queue.submit.bind(device.queue);
        device.queue.submit = (commands) => {
            if (phase) phase.submits++;
            submit(commands);
        };
        // The prefill QKV shader reads rotation pairs at binding 8 and
        // positions at 12. Count an upload once even across multiple groups.
        const writes = new WeakMap();
        if (measureRope) {
            const bind = device.createBindGroup.bind(device);
            device.createBindGroup = (options) => {
                if (phase?.rope && options.entries.some(({ binding }) => binding === 12)) {
                    const buffer = options.entries.find(({ binding }) => binding === 8).resource.buffer;
                    phase.rope.layers++;
                    if (writes.has(buffer)) {
                        phase.rope.writes++;
                        phase.rope.writeBytes += writes.get(buffer);
                        writes.delete(buffer);
                    }
                }
                return bind(options);
            };
        }
        if (comparePrefill || compareHandoff || measureRope) {
            const write = device.queue.writeBuffer.bind(device.queue);
            device.queue.writeBuffer = (buffer, offset, data, start = 0, size) => {
                if (phase?.writeBytes !== undefined) {
                    const unit = data.BYTES_PER_ELEMENT ?? 1;
                    const bytes = size === undefined ? data.byteLength - start * unit : size * unit;
                    phase.writeBytes += bytes;
                    if (phase.rope) writes.set(buffer, bytes);
                }
                write(buffer, offset, data, start, size);
            };
        }
        const create = device.createBuffer.bind(device);
        device.createBuffer = (options) => {
            const buffer = create(options);
            if (options.usage & GPUBufferUsage.MAP_READ) {
                const map = buffer.mapAsync.bind(buffer);
                buffer.mapAsync = (...args) => {
                    if (phase) phase.maps++;
                    return map(...args);
                };
            }
            return buffer;
        };

        const signal = new AbortController().signal;
        const results = [];
        let reference;
        // Each tiny sliding layer needs 5,184 bytes and each global layer needs 6,048.
        // The first 16 layers of the 48-layer schedule span two GPU submissions.
        const cases = fullDepth ? [[14 * 5184 + 2 * 6048, 16]]
            : [[0, 0], [6 * 1024, 1], [12 * 1024, 2], [4 * 1024 ** 2, "full"]];
        if (measureRope) {
            cases.unshift([0, 0]);
            cases.push([4 * 1024 ** 2, "full"]);
        }
        const content = fullDepth && !comparePrefill && !compareHandoff && !measureRope && !compareChunks ? "hello" : "hello ".repeat(24);
        for (const [gpuLimit, prefix] of cases) {
            const cache = createWeightCache(device, { gpuLimit, ramLimit: 4 * 1024 ** 2 }, { signal });
            const kernels = await createFlashKernels(device, signal, cache);
            kernels.gemmaAttention = await createGemmaAttention(device, signal);
            const runs = ["cold", "warm"];
            if (compareChunks) runs.push("32-row control");
            else if (prefix && compareHandoff) runs.push("handoff control");
            else if (prefix && comparePrefill) runs.push("prefill control");
            else if (!measureRope && prefix && prefix !== "full") runs.push("paged control");
            for (const run of runs) {
                // Preserve the warm weight cache. Change one optimization per control.
                const active = { ...kernels };
                // Keep the historical multi-batch traces reproducible on portable devices.
                if (!compareChunks || run === "32-row control") active.gemmaPrefillRows = 32;
                if (run === "paged control") active.gemmaResident = null;
                if (run === "handoff control") {
                    // Same prefill allocations and work. Force the decoder to seed from host KV.
                    active.releaseGemmaPrefillScratch = () => kernels.releaseGemmaPrefillScratch(false);
                }
                if (run === "prefill control") {
                    active.beginGemmaPrefill = (rows, batch) => kernels.beginGemmaPrefill(rows, batch, { budget: 0 });
                }
                const ids = [], counts = {};
                function begin(name) {
                    phase = counts[name] = { submits: 0, maps: 0 };
                    if (compareHandoff || ((comparePrefill || measureRope) && name === "prefill")) phase.writeBytes = 0;
                    if (measureRope && name === "prefill") phase.rope = { layers: 0, writes: 0, writeBytes: 0 };
                }
                let start, before;
                const batches = [];
                const result = await generateGemma(active, model, {
                    signal, gemmaHalfKv: half, messages: [{ role: "user", content }], maxTokens: fullDepth ? 3 : 8,
                    onProgress: compareChunks ? ({ stage, layer, first, current }) => {
                        if (stage === "prefill" && layer === 0) batches.push(current - first + 1);
                    } : undefined,
                    onPrefillStart() {
                        begin("prefill");
                        if (compareChunks) {
                            before = cache.stats();
                            start = performance.now();
                        }
                    },
                    onPrefillEnd() {
                        if (compareChunks) {
                            const ms = performance.now() - start, after = cache.stats();
                            const hostBytes = after.fileBytes - before.fileBytes + after.ramHits - before.ramHits;
                            Object.assign(phase, { batches, ms, hostBytes, gpuBytes: after.gpuHits - before.gpuHits });
                        }
                        begin("head");
                    },
                    onToken({ id }) {
                        if (id === undefined) return;
                        if (!ids.length) begin("decode");
                        ids.push(id);
                    },
                });
                phase = undefined;
                reference ??= ids.join(",");
                if (ids.join(",") !== reference) throw new Error("Greedy token IDs changed between cache configurations.");
                const mode = result.residentSteps ? "full" : result.partialLayers ?? 0;
                const expected = run === "paged control" ? 0 : prefix;
                if (mode !== expected || (expected && (result.partialSteps ?? result.residentSteps) !== ids.length - 1)) {
                    throw new Error(`Unexpected Gemma decode path at ${gpuLimit} bytes (${run}).`);
                }
                if (run === "prefill control") {
                    const warm = results.at(-1), saved = warm.prefillKv?.reusedBytes;
                    if (!saved || warm.prefillKv.uploadedBytes || result.prefillKv?.uploadedBytes !== saved ||
                        counts.prefill.writeBytes - warm.prefill.writeBytes !== saved ||
                        counts.prefill.submits !== warm.prefill.submits || counts.prefill.maps !== warm.prefill.maps) {
                        throw new Error(`Unexpected Gemma prefill traffic at ${gpuLimit} bytes.`);
                    }
                }
                if (run === "handoff control") {
                    const warm = results.at(-1), saved = warm.decodeKv?.reusedBytes;
                    if (!saved || warm.decodeKv.uploadedBytes || result.decodeKv?.uploadedBytes !== saved ||
                        counts.decode.writeBytes - warm.decode.writeBytes !== saved ||
                        counts.prefill.writeBytes !== warm.prefill.writeBytes || counts.head.writeBytes !== warm.head.writeBytes ||
                        counts.decode.submits !== warm.decode.submits || counts.decode.maps !== warm.decode.maps) {
                        throw new Error(`Unexpected Gemma KV handoff traffic at ${gpuLimit} bytes.`);
                    }
                }
                if (measureRope) counts.ids = ids;
                results.push({ gpuLimit, run, ...result, ...counts });
            }
        }
        return results;
    } finally {
        device.destroy();
    }
}
