import { decodeTileRows } from "./gemma4-decode-tiles.js";

// WebGPU exposes portable timestamps at compute-pass boundaries. Only an
// explicitly profiled benchmark splits resident passes into operation groups.
// Portable limit of 4,096 queries per set, two per compute pass.
export const passesPerSet = 2048;
const bytesPerPass = 2 * BigUint64Array.BYTES_PER_ELEMENT;

export function projectionGroup({ name }) {
    const id = name?.replace(/^blk\.\d+\./, "").replace(/\.weight$/, "");
    switch (id) {
        case "attn_q": case "attn_k": case "attn_v": return "qkv";
        case "attn_output": return "attentionOutput";
        case "ffn_gate": return "ffnGate";
        case "ffn_up": return "ffnUp";
        case "ffn_down": return "ffnDown";
        case "output": case "token_embd": return "vocabulary";
        default: return "projection";
    }
}

function addPass(groups, label, ms) {
    const group = groups[label] ??= { passes: 0, ms: 0 };
    group.passes++;
    group.ms += ms;
}

export function summarizeTimestamps(labels, times, skipped, ranges = []) {
    const groups = {}, windows = [];
    let window;
    let previous, active = 0n, gap = 0n, invalid = 0, zero = 0, overlaps = 0;
    for (const [i, label] of labels.entries()) {
        const range = ranges[windows.length];
        if (range?.offset === i) {
            window = { first: range.first, last: range.last, passes: 0, passMs: 0, groups: {} };
            windows.push(window);
        }
        const start = times[2 * i], end = times[2 * i + 1];
        // Unwritten queries resolve to zero. Reject a reversed range before
        // subtraction, and subtract as integers even for large clock epochs.
        if (end < start || start === 0n) {
            invalid++;
            previous = undefined;
            continue;
        }
        if (previous !== undefined) {
            if (start >= previous) gap += start - previous;
            else overlaps++;
        }
        previous = end;
        const duration = end - start;
        if (!duration) zero++;
        const ms = Number(duration) / 1e6;
        addPass(groups, label, ms);
        if (window) {
            addPass(window.groups, label, ms);
            window.passes++;
            window.passMs += ms;
        }
        active += duration;
    }
    const passes = labels.length - invalid;
    return {
        passes, skipped, invalid, zero, overlaps, groups,
        ...(windows.length && !invalid && !skipped ? { windows } : {}),
        passMs: passes ? Number(active) / 1e6 : null,
        gapMs: passes > 1 && !invalid && !overlaps ? Number(gap) / 1e6 : null,
    };
}

// Only track the first pass of each 32-position range. A partial step
// marks the same position in both the resident prefix and paged suffix.
function markPosition(phase, position) {
    const ranges = phase?.ranges;
    if (!ranges || phase.skipped) return;
    const previous = ranges.at(-1);
    if (previous?.last === position) return;
    if (previous ? previous.last + 1 !== position : phase.labels.length !== 0) {
        // A replayed greedy pair can move backwards. Retain the phase total,
        // but do not attribute its speculative work to a clean sequence.
        phase.ranges = undefined;
    } else if (!previous || position % decodeTileRows === 0) {
        ranges.push({ first: position, last: position, offset: phase.labels.length });
    } else previous.last = position;
}

// Query sets are fresh for each trial, so an abandoned encoder during a
// memory retry cannot contribute timestamps from an earlier trial. Resolve
// all phases with a single submission and mapping after the measured work.
export async function createGemmaProfiler(device, names, setsPerPhase = 1, generation) {
    if (!device.features.has("timestamp-query")) return null;
    // Plan for six passes per resident layer and one vocabulary pass.
    // The first token is scored in "head". Paged projections can split into
    // many more passes, so grow each reservation from actual trial counts.
    const maxSets = generation ? 128 : setsPerPhase; // At most 4 MiB per phase per buffer.
    const counts = new Map(names.map((name) => [name, setsPerPhase]));
    if (generation) {
        const passes = (generation.maxTokens - 1) * (generation.layers * 6 + 1);
        counts.set("decode", Math.min(maxSets, Math.max(setsPerPhase, Math.ceil(passes / passesPerSet))));
    }
    // The benchmark wraps device.createBuffer after initialization. Keep
    // profiling buffer growth out of inference memory and readback counters.
    const createBuffer = device.createBuffer.bind(device);
    const sets = new Map();
    let resolve, read, current, failed = false;
    function clear() {
        current = undefined;
        for (const { queries } of sets.values()) for (const set of queries) set.destroy();
        sets.clear();
    }
    function destroy() {
        clear();
        resolve?.destroy();
        read?.destroy();
    }
    async function prepare() {
        if (failed) return;
        device.pushErrorScope("out-of-memory");
        device.pushErrorScope("validation");
        try {
            const size = [...counts.values()].reduce((sum, n) => sum + n, 0) * passesPerSet * bytesPerPass;
            if (!resolve || resolve.size < size) {
                resolve?.destroy();
                read?.destroy();
                resolve = createBuffer({ size, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
                read = createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
            }
            let offset = 0;
            for (const [name, count] of counts) {
                const queries = [], capacity = count * passesPerSet;
                sets.set(name, { queries, capacity, offset, labels: [], skipped: 0, ranges: name === "decode" ? [] : undefined });
                offset += capacity * bytesPerPass;
                for (let i = 0; i < count; i++) {
                    queries.push(device.createQuerySet({ type: "timestamp", count: passesPerSet * 2 }));
                }
            }
        } catch {
            failed = true;
        } finally {
            const errors = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
            if (errors.some(Boolean)) failed = true;
            if (failed) destroy();
        }
    }
    await prepare();
    if (failed) return null;
    return {
        destroy, capacity: maxSets * passesPerSet,
        initialPasses: Object.fromEntries([...counts].map(([name, count]) => [name, count * passesPerSet])),
        async start() { if (!sets.size) await prepare(); },
        phase(name) { current = sets.get(name); },
        position(value) { markPosition(current, value); },
        begin(encoder, group, previous) {
            if (!current) return previous ?? encoder.beginComputePass();
            previous?.end();
            const { labels, queries } = current;
            if (labels.length >= current.capacity) {
                current.skipped++;
                return encoder.beginComputePass();
            }
            const querySet = queries[Math.floor(labels.length / passesPerSet)];
            const index = 2 * (labels.length % passesPerSet);
            labels.push(typeof group === "string" ? group : projectionGroup(group));
            return encoder.beginComputePass({ timestampWrites: {
                querySet, beginningOfPassWriteIndex: index, endOfPassWriteIndex: index + 1,
            } });
        },
        async finish(phases) {
            if (failed) return "GPU timing unavailable";
            const used = [...sets].filter(([, set]) => set.labels.length);
            device.pushErrorScope("validation");
            try {
                if (used.length) {
                    const encoder = device.createCommandEncoder();
                    for (const [, { queries, labels, offset }] of used) {
                        for (let i = 0; i < labels.length; i += passesPerSet) {
                            const count = Math.min(passesPerSet, labels.length - i);
                            encoder.resolveQuerySet(queries[i / passesPerSet], 0, 2 * count, resolve, offset + i * bytesPerPass);
                        }
                        encoder.copyBufferToBuffer(resolve, offset, read, offset, labels.length * bytesPerPass);
                    }
                    device.queue.submit([encoder.finish()]);
                    await read.mapAsync(GPUMapMode.READ);
                    const bytes = read.getMappedRange();
                    for (const [name, { labels, offset, skipped, capacity, ranges }] of used) {
                        const times = new BigUint64Array(bytes, offset, labels.length * 2);
                        phases[name].gpu = { capacity, ...summarizeTimestamps(labels, times, skipped, ranges) };
                        if (skipped) counts.set(name, Math.min(maxSets, Math.ceil((labels.length + skipped) / passesPerSet)));
                    }
                }
            } catch {
                failed = true;
            } finally {
                if (read.mapState === "mapped") read.unmap();
                clear();
                if (await device.popErrorScope()) failed = true;
            }
            if (failed) {
                for (const phase of Object.values(phases)) delete phase.gpu;
                return "GPU timing unavailable";
            }
        },
    };
}
