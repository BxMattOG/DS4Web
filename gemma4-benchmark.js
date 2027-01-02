import { createFlashKernels } from "./flash-kernels.js";
import { loadModel } from "./flash-weights.js";
import { createGemmaAttention } from "./gemma4-attention.js";
import { benchmarkComparison, benchmarkDecode, benchmarkRates, benchmarkSchedule, benchmarkVariants } from "./gemma4-benchmark-report.js";
import { generateGemma } from "./gemma4-engine.js";
import { defaultDecodeTileThreshold } from "./gemma4-decode-tiles.js";
import { checkPairedScaleBudget, fixedQ4Plan, pairedScalePlan, prepareFixedQ4, preparePairedScales } from "./gemma4-paired.js";
import { createGemmaProfiler } from "./gemma4-profiler.js";
import { createGemmaTokenizer } from "./gemma4-tokenizer.js";
import { availableLocalRam, createWeightCache, planWeightCache, weightUploadWindow } from "./weight-cache.js";

const MiB = 1024 ** 2;

// Only the disposable worker instruments the device. Host timers observe
// existing API calls. The optional query resolve runs outside these phases.
export function benchmarkCounters(device, cache, profile = false, profiler = null, trackBuffers = false) {
    let current, before, started, liveBytes = 0;
    const queue = device.queue;
    const submit = queue.submit.bind(queue), write = queue.writeBuffer.bind(queue), create = device.createBuffer.bind(device);
    queue.submit = (commands) => {
        if (current) current.submissions++;
        if (!current?.host) return submit(commands);
        const start = performance.now();
        current.host.firstSubmitMs ??= start - started;
        submit(commands);
        current.host.submitMs += performance.now() - start;
    };
    queue.writeBuffer = (buffer, offset, data, start = 0, size) => {
        if (current) {
            const unit = data.BYTES_PER_ELEMENT ?? 1;
            current.writeBytes += size === undefined ? data.byteLength - start * unit : size * unit;
        }
        if (!current?.host) return write(buffer, offset, data, start, size);
        const t0 = performance.now();
        write(buffer, offset, data, start, size);
        current.host.writeMs += performance.now() - t0;
    };
    device.createBuffer = (options) => {
        const host = options.mappedAtCreation && current?.host;
        const start = host ? performance.now() : 0;
        const buffer = create(options);
        if (trackBuffers) {
            // Logical buffer sizes include cache entries and pooled scratch.
            // Queued commands may keep physical allocations alive for longer.
            const destroy = buffer.destroy.bind(buffer);
            let bytes = buffer.size;
            liveBytes += bytes;
            if (current) current.peakBufferBytes = Math.max(current.peakBufferBytes, liveBytes);
            buffer.destroy = () => {
                liveBytes -= bytes;
                bytes = 0;
                destroy();
            };
        }
        if (current && options.mappedAtCreation) current.mappedUploadBytes += options.size;
        if (host) {
            // The ordinary tile upload allocates, copies and unmaps in one
            // synchronous loop. It never calls queue.writeBuffer.
            const unmap = buffer.unmap;
            buffer.unmap = () => {
                unmap.call(buffer);
                host.mappedUploadMs += performance.now() - start;
                buffer.unmap = unmap;
            };
        }
        if (options.usage & GPUBufferUsage.MAP_READ) {
            const map = buffer.mapAsync.bind(buffer);
            buffer.mapAsync = (mode, offset = 0, size) => {
                if (current && (mode & GPUMapMode.READ)) {
                    current.readbacks++;
                    current.readbackBytes += size ?? buffer.size - offset;
                    const { host } = current;
                    if (host) {
                        const t0 = performance.now();
                        return map(mode, offset, size).then(() => { host.mapWaitMs += performance.now() - t0; });
                    }
                }
                return map(mode, offset, size);
            };
        }
        return buffer;
    };
    return {
        profiler, variant: {},
        drain: profile ? async (done) => {
            const start = performance.now();
            await done;
            current.host.drainWaitMs += performance.now() - start;
        } : null,
        projection(kind, count) {
            if (current) current.projections[kind] = (current.projections[kind] ?? 0) + count;
        },
        phase(phases, name) {
            const after = cache.stats();
            if (current) {
                for (const key of ["gpuHits", "ramHits", "fileBytes", "streamBytes", "streamWindows", "streamFences", "streamWaits", "streamWaitMs"]) {
                    current[key] = after[key] - before[key];
                }
                current.uploadBytes = current.writeBytes + current.mappedUploadBytes;
            }
            before = after;
            profiler?.phase(name);
            current = name ? (phases[name] = { submissions: 0, readbacks: 0, readbackBytes: 0,
                writeBytes: 0, mappedUploadBytes: 0, projections: {} }) : null;
            if (trackBuffers && current) current.peakBufferBytes = liveBytes;
            if (profile && current) {
                started = performance.now();
                current.host = { firstSubmitMs: null, writeMs: 0, mappedUploadMs: 0, submitMs: 0, mapWaitMs: 0, drainWaitMs: 0 };
            }
        },
    };
}

export function benchmarkPrompts(tokenizer, { opening, assistant, followup, exact }, vocab, context, maxTokens) {
    const turns = [];
    function add(turn, chat) {
        const { ids } = chat;
        if (!Array.isArray(ids) || !ids.length || ids.some((id) => !Number.isSafeInteger(id) || id < 0 || id >= vocab)) {
            throw new Error("Provide a nonempty array of valid Gemma token IDs for " + turn + ".");
        }
        if (ids.length + maxTokens > context) throw new Error("Shorten the " + turn + " prompt or generation limit.");
        turns.push({ turn, chat });
    }
    if (exact) {
        // IDs include the entire chat template. Keep the matching prefix
        // protected if the sliding history wraps while generating the reply.
        for (const [turn, ids] of [["opening", opening], ["follow-up", followup]]) {
            if (turn === "follow-up" && followup == null) break;
            add(turn, { ids, embeddings: new Map(), visionEnds: new Map(), replyStart: ids?.length });
        }
        if (turns.length === 2) {
            let shared = 0;
            while (shared < opening.length && opening[shared] === followup[shared]) shared++;
            turns[0].chat.replyStart = shared;
        }
    } else {
        if (!opening?.trim()) throw new Error("Enter an opening prompt.");
        const messages = [{ role: "user", content: opening }];
        add("opening", tokenizer.chat(messages, false));
        // A fixed assistant turn keeps the next prompt identical even if logits diverge.
        if (followup?.trim()) add("follow-up", tokenizer.chat([...messages,
            { role: "assistant", content: assistant }, { role: "user", content: followup }], false));
    }
    return turns;
}

async function promptHash(ids) {
    const words = new DataView(new ArrayBuffer(4 * ids.length));
    ids.forEach((id, i) => words.setUint32(i * 4, id, true));
    const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", words.buffer));
    return Array.from(hash, (n) => n.toString(16).padStart(2, "0")).join("");
}

async function measureTurn(runtime, entry, promptCache, turn, progress) {
    const { counters, cache, kernels, model, options, kvLimit, signal, references } = runtime;
    const { variant, stage, round } = entry;
    const active = { ...kernels };
    if (variant.rows) active.gemmaPrefillRows = variant.rows;
    if (variant.retainKv === false) active.beginGemmaPrefill = undefined;

    const phases = {}, batches = [], tokenMs = [], ids = [], optimizations = [];
    let start, prefillMs, headStart, reused, logits, lastProgress = 0;
    counters.variant = variant;
    counters.earlyTiles = variant.decodeTileThreshold ? new Set() : null;
    await counters.profiler?.start();
    const t0 = performance.now();
    const result = await generateGemma(active, model, {
        messages: [], signal, promptCache, kvLimit, maxTokens: options.maxTokens, gemmaHalfKv: options.half,
        gemmaPagedFusion: variant.pagedFusion, gemmaWidePrefill: variant.widePrefill, gemmaFourQuery: variant.fourQuery,
        onOptimization(note) { optimizations.push(note); },
        onPrefillStart(position) {
            reused = position;
            counters.phase(phases, "prefill");
            start = performance.now();
        },
        onPrefillEnd() {
            headStart = performance.now();
            prefillMs = headStart - start;
            counters.phase(phases, "head");
        },
        onPromptLogits(row) { logits = row; },
        onToken({ id }) {
            if (id === undefined) return;
            tokenMs.push(performance.now() - t0);
            ids.push(id);
            if (ids.length === 1) counters.phase(phases, "decode");
        },
        onProgress({ stage, first, current, total, layer }) {
            if (stage === "prefill" && layer === 0) batches.push(current - first + 1);
            const now = performance.now();
            if (now - lastProgress > 750) {
                progress(`${stage} ${current}/${total}`);
                lastProgress = now;
            }
        },
    });
    const elapsedMs = performance.now() - t0;
    counters.phase(phases);
    const profileError = await counters.profiler?.finish(phases);
    if (counters.earlyTiles) result.earlyTileSteps = counters.earlyTiles.size;
    const fresh = result.promptTokens - reused;
    const current = { ids, logits, hidden: promptCache.prefix.hidden };
    // Keep warm references per turn inside the worker. On a tiled or Intel
    // adapter, compare the two portable FFN variants directly as well.
    if (stage === "warmup" && variant.id === "default") references.set(turn, current);
    if (stage === "warmup" && variant.ffnRows === 1) references.set("portable-" + turn, current);
    const comparison = stage === "cold" ? null : benchmarkComparison(references.get(turn), current);
    const portable = variant.ffnRows === 2 && references.get("portable-" + turn);
    const portableComparison = portable ? benchmarkComparison(portable, current) : undefined;
    const { gpuBytes, gpuLimit, ramBytes, ramLimit, gpuReduced, ramReduced, monitorUnavailable, streamReduced } = cache.stats();
    const { residentLayers, decodeMode } = benchmarkDecode(result, model.layers.length);
    const headMs = tokenMs.length ? tokenMs[0] - (headStart - t0) : null;
    return { stage, round, variant: variant.id, turn, fresh, reused, batches, phases, profileError, result, residentLayers, decodeMode, tokenMs, elapsedMs,
        rates: benchmarkRates({ fresh, prefillMs, headMs, tokenMs }), comparison, portableComparison, optimizations,
        cache: { gpuBytes, gpuLimit, ramBytes, ramLimit, gpuReduced, ramReduced, monitorUnavailable, streamReduced } };
}

export async function runGemmaBenchmark(device, files, options, signal, send) {
    const { source, repeats, experiment, powerPreference, profile } = options;
    const micro = source === "micro";
    let profiler;
    const info = device.adapterInfo ?? {};
    const adapter = Object.fromEntries(["vendor", "architecture", "description", "isFallbackAdapter",
        "subgroupMinSize", "subgroupMaxSize"].map((key) => [key, info[key]]));
    const common = {
        started: new Date().toISOString(), browser: navigator.userAgent, adapter, powerPreference,
        source, repeats, experiment, subgroups: device.features.has("subgroups"),
        defaultStreamWindowBytes: weightUploadWindow / 2,
    };
    const prepare = async (cache, gemmaTileLimit, layers) => {
        if (profile) {
            const phases = micro ? ["projection"] : ["prefill", "head", "decode"];
            profiler = await createGemmaProfiler(device, phases, source === "model" ? 8 : 1,
                micro ? undefined : { layers, maxTokens: options.maxTokens });
        }
        common.profiling = profiler ? "gpu" : profile ? "host" : "off";
        common.maxPassesPerPhase = profiler?.capacity ?? null;
        if (profiler) common.initialPassesByPhase = profiler.initialPasses;
        const counters = benchmarkCounters(device, cache, profile, profiler, ["wide", "queue", "paired-scales", "fixed-q4", "prefill-pairs"].includes(experiment));
        const kernels = await createFlashKernels(device, signal, cache, { gemmaBenchmark: counters, gemmaTileLimit });
        return { kernels, counters };
    };
    try {
        const run = micro ? (await import("./gemma4-microbenchmark.js")).runGemmaMicrobenchmark : runGenerationBenchmark;
        await run(device, files, options, signal, send, common, prepare);
    } finally { profiler?.destroy(); }
}

async function runGenerationBenchmark(device, files, options, signal, send, common, prepare) {
    const { source, repeats, maxTokens, experiment } = options;
    if (!Number.isSafeInteger(maxTokens) || maxTokens < 1 || maxTokens > 512) throw new Error("Choose 1 to 512 output tokens.");
    const synthetic = source !== "model";
    const paired = experiment === "paired-scales", fixed = experiment === "fixed-q4";
    if (fixed && (!["model", "full", "partial"].includes(source) || maxTokens < 3)) {
        throw new Error("Fixed Q4 needs at least one resident layer and three output tokens. Use Selected GGUF, Synthetic · full or Synthetic · partial.");
    }
    if (paired && ((synthetic && source !== "full") || maxTokens < 3)) {
        throw new Error("Paired scales require Selected GGUF or Synthetic · full and at least three output tokens.");
    }
    if (!synthetic && !files?.length) throw new Error("Choose a local Gemma GGUF first.");
    send({ progress: "Preparing Gemma weights and prompts…" });
    // Exercise two sets of 16 Q4 blocks per row and uneven last tiles on the small fixture.
    const fixture = synthetic ? (await import("./gemma4-fixture.js")).makeGemmaFixture(paired || fixed ? { hidden: 1024 } : {}) : null;
    const model = await loadModel(fixture?.file ?? files, fixture?.shape);
    if (model.shape.family !== "gemma4") throw new Error("The benchmark requires Gemma 4 language weights.");
    signal.throwIfAborted();
    const tokenizer = createGemmaTokenizer(model);
    const prompts = benchmarkPrompts(tokenizer, options, model.shape.vocab, model.context, maxTokens);
    const available = synthetic ? null : await availableLocalRam(signal);
    const kvLimit = available === null ? 1024 ** 3 : Math.min(4 * 1024 ** 3, Math.floor(available / 4));
    const fileBytes = synthetic ? fixture.file.size : files.reduce((total, file) => total + file.size, 0);
    const layout = paired ? pairedScalePlan(model, device.limits) : null;
    // Leave room for one complete layer of the wider synthetic FFN in partial mode.
    const partialBytes = fixed ? 64 * 1024 : 6144;
    const budget = synthetic ? { gpuLimit: source === "full" ? 4 * MiB : source === "paged" ? 0 : partialBytes, ramLimit: 4 * MiB }
        : planWeightCache(fileBytes + (layout?.bytes ?? 0), available === null ? null : available - kvLimit, options.weightCache);
    if (layout && !synthetic) budget.ramLimit = Math.min(fileBytes, budget.ramLimit);
    // Tiny synthetic matrices otherwise fit in one upload each. Scale the
    // window for all variants in the dedicated queue comparison only.
    if (synthetic && experiment === "queue") common.defaultStreamWindowBytes = 1024;
    // Reserve the entire second layout before the first weight enters the cache.
    const cacheBudget = layout ? { ...budget, gpuLimit: Math.max(0, budget.gpuLimit - layout.bytes) } : budget;
    const cache = createWeightCache(device, cacheBudget, {
        signal, streamWindowBytes: common.defaultStreamWindowBytes,
        measureRam: available === null ? undefined : () => availableLocalRam(signal),
    });
    const { kernels, counters } = await prepare(cache, synthetic ? (paired || fixed ? 2048 : 512) : Infinity, model.layers.length);
    const fixedPlan = fixed ? fixedQ4Plan(model, device.limits, budget, counters.tileRows) : null;
    const minimumGpuBytes = layout && checkPairedScaleBudget(layout, budget, counters.tileRows);
    kernels.gemmaAttention = await createGemmaAttention(device, signal, counters.profiler);
    const rowLimit = kernels.gemmaPrefillRows ?? 32;
    const wideRows = kernels.gemmaWideRows(model.shape.hidden);
    const paths = { ...counters.paths, decodeTileThreshold: defaultDecodeTileThreshold(common.adapter) };
    const { variants, skipped } = benchmarkVariants(experiment, rowLimit, paths, wideRows);
    const schedule = [...benchmarkSchedule(variants, repeats)];
    const turns = await Promise.all(prompts.map(async ({ turn, chat }) => ({
        turn, tokens: chat.ids.length, sha256: await promptHash(chat.ids),
    })));
    const total = schedule.length * turns.length;
    const header = {
        ...common, schema: "ds4web-gemma-benchmark/1", paths, fileBytes, layers: model.layers.length,
        quantization: model.quantization, context: model.context,
        ffnGgmlTypes: [...new Set(model.layers.map((l) => l.tensor("ffn_gate").type))],
        precision: options.half ? "FP16" : "FP32", maxTokens, exact: options.exact,
        requestedCache: synthetic ? null : options.weightCache, budget, kvLimit, rowLimit, wideRows,
        variants, skipped, turns, total,
        ...(layout ? { pairedScaleBytes: layout.bytes, minimumGpuBytes } : {}),
    };
    send({ benchmarkHeader: header });
    const runtime = { counters, cache, kernels, model, options, kvLimit, signal, references: new Map() };
    try {
        await runSchedule(runtime, schedule, prompts, tokenizer, send, { total, device, layout, fixedPlan });
    } finally {
        counters.paired?.destroy();
    }
}

export function checkFixedQ4Trial(trial, reference) {
    if (trial.decodeMode !== "partial" && trial.decodeMode !== "full") {
        throw new Error("Fixed Q4 needs resident decode throughout the turn. Increase the GPU cache or shorten the prompt.");
    }
    if (reference && (reference.decodeMode !== trial.decodeMode || reference.residentLayers !== trial.residentLayers)) {
        throw new Error("GPU residency changed during the Fixed Q4 comparison. Retry with a stable weight budget.");
    }
    if (trial.variant === "fixed-q4" && !trial.phases.decode?.projections?.fixedQ4Down) {
        throw new Error("No Fixed Q4 dispatches. The comparison is invalid.");
    }
}

async function runSchedule(runtime, schedule, prompts, tokenizer, send, { total, device, layout, fixedPlan }) {
    const { counters, cache, signal } = runtime;
    const residency = new Map();
    let completed = 0;
    for (const entry of schedule) {
        // Weight cache and compiled pipelines are shared. Each pair starts
        // with no prompt history and only its follow-up can reuse a prefix.
        const promptCache = {};
        for (const { turn, chat } of prompts) {
            signal.throwIfAborted();
            promptCache.tokenizer = { ...tokenizer, chat: () => chat };
            const progress = (detail) => send({ progress: `${completed + 1}/${total} · ${entry.variant.label} · ${entry.stage} ${entry.round || ""} · ${turn} · ${detail}` });
            const trial = await measureTurn(runtime, entry, promptCache, turn, progress);
            signal.throwIfAborted();
            const lastCold = entry.stage === "cold" && completed + 1 === prompts.length;
            if (fixedPlan) {
                checkFixedQ4Trial(trial, residency.get(turn));
                if (entry.stage === "warmup" && entry.variant.id === "default") {
                    residency.set(turn, { decodeMode: trial.decodeMode, residentLayers: trial.residentLayers });
                }
                if (lastCold) {
                    counters.fixedQ4 = await prepareFixedQ4(device, fixedPlan, signal);
                    trial.fixedQ4Setup = counters.fixedQ4.setup;
                }
            }
            if (layout) {
                if (trial.decodeMode !== "full") {
                    throw new Error("Paired scales require full GPU decode on both paths. Check the cache budget and output length.");
                }
                // Prepare once after the cold turns. Both measured paths keep both
                // layouts alive and use identical prefill and attention settings.
                if (lastCold) {
                    send({ progress: "Packing paired FFN scales on the GPU…" });
                    counters.paired = await preparePairedScales(device, cache, counters.tileRows, layout, signal);
                    trial.pairedSetup = counters.paired.setup;
                }
                if (entry.variant.pairedScales && !trial.phases.decode?.projections.pairedDown) {
                    throw new Error("No paired FFN dispatches. The comparison is invalid.");
                }
            }
            send({ benchmarkTrial: trial });
            completed++;
        }
    }
}
