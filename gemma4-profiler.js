// WebGPU exposes portable timestamps at compute-pass boundaries. Only an
// explicitly profiled benchmark splits resident passes into operation groups.
// Portable limit of 4,096 queries per set, two per compute pass.
export const passesPerSet = 2048;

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

export function summarizeTimestamps(labels, times, skipped) {
    const groups = {};
    let previous, active = 0n, gap = 0n, invalid = 0, zero = 0, overlaps = 0;
    for (const [i, label] of labels.entries()) {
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
        const group = groups[label] ??= { passes: 0, ms: 0 };
        group.passes++;
        group.ms += Number(duration) / 1e6;
        active += duration;
    }
    const passes = labels.length - invalid;
    return {
        passes, skipped, invalid, zero, overlaps, groups,
        passMs: passes ? Number(active) / 1e6 : null,
        gapMs: passes > 1 && !invalid && !overlaps ? Number(gap) / 1e6 : null,
    };
}

// Query sets are fresh for each trial, so an abandoned encoder during a
// memory retry cannot contribute timestamps from an earlier trial. Resolve
// all phases with a single submission and mapping after the measured work.
export async function createGemmaProfiler(device, names, setsPerPhase = 1) {
    if (!device.features.has("timestamp-query")) return null;
    const capacity = passesPerSet * setsPerPhase;
    const phaseBytes = capacity * 2 * 8, size = phaseBytes * names.length;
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
            resolve ??= device.createBuffer({ size, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
            read ??= device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
            for (const [index, name] of names.entries()) {
                const queries = [];
                sets.set(name, { queries, offset: index * phaseBytes, labels: [], skipped: 0 });
                for (let i = 0; i < setsPerPhase; i++) {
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
        destroy, capacity,
        async start() { if (!sets.size) await prepare(); },
        phase(name) { current = sets.get(name); },
        begin(encoder, group, previous) {
            if (!current) return previous ?? encoder.beginComputePass();
            previous?.end();
            const { labels, queries } = current;
            if (labels.length >= capacity) {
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
                            encoder.resolveQuerySet(queries[i / passesPerSet], 0, 2 * count, resolve, offset + i * 16);
                        }
                        encoder.copyBufferToBuffer(resolve, offset, read, offset, labels.length * 16);
                    }
                    device.queue.submit([encoder.finish()]);
                    await read.mapAsync(GPUMapMode.READ);
                    const bytes = read.getMappedRange();
                    for (const [name, { labels, offset, skipped }] of used) {
                        const times = new BigUint64Array(bytes, offset, labels.length * 2);
                        phases[name].gpu = summarizeTimestamps(labels, times, skipped);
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
