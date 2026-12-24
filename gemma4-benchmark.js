import { createFlashKernels } from "./flash-kernels.js";
import { loadModel } from "./flash-weights.js";
import { createGemmaAttention } from "./gemma4-attention.js";
import { benchmarkComparison, benchmarkDecode, benchmarkRates, benchmarkSchedule, benchmarkVariants } from "./gemma4-benchmark-report.js";
import { generateGemma } from "./gemma4-engine.js";
import { createGemmaTokenizer } from "./gemma4-tokenizer.js";
import { availableLocalRam, createWeightCache, planWeightCache, weightUploadWindow } from "./weight-cache.js";

const MiB = 1024 ** 2;

// Only the disposable benchmark worker instruments the device. Do not insert
// queue fences or map a buffer a second time to obtain measurements.
export function benchmarkCounters(device, cache) {
    let current, before;
    const queue = device.queue;
    const submit = queue.submit.bind(queue), write = queue.writeBuffer.bind(queue), create = device.createBuffer.bind(device);
    queue.submit = (commands) => {
        if (current) current.submissions++;
        submit(commands);
    };
    queue.writeBuffer = (buffer, offset, data, start = 0, size) => {
        if (current) {
            const unit = data.BYTES_PER_ELEMENT ?? 1;
            current.writeBytes += size === undefined ? data.byteLength - start * unit : size * unit;
        }
        write(buffer, offset, data, start, size);
    };
    device.createBuffer = (options) => {
        const buffer = create(options);
        if (current && options.mappedAtCreation) current.mappedUploadBytes += options.size;
        if (options.usage & GPUBufferUsage.MAP_READ) {
            const map = buffer.mapAsync.bind(buffer);
            buffer.mapAsync = (mode, offset = 0, size) => {
                if (current && (mode & GPUMapMode.READ)) {
                    current.readbacks++;
                    current.readbackBytes += size ?? buffer.size - offset;
                }
                return map(mode, offset, size);
            };
        }
        return buffer;
    };
    return {
        variant: {},
        projection(kind, count) {
            if (current) current.projections[kind] = (current.projections[kind] ?? 0) + count;
        },
        phase(phases, name) {
            const after = cache.stats();
            if (current) {
                for (const key of ["gpuHits", "ramHits", "fileBytes", "streamBytes", "streamWindows", "streamWaits", "streamWaitMs"]) {
                    current[key] = after[key] - before[key];
                }
                current.uploadBytes = current.writeBytes + current.mappedUploadBytes;
            }
            before = after;
            current = name ? (phases[name] = { submissions: 0, readbacks: 0, readbackBytes: 0,
                writeBytes: 0, mappedUploadBytes: 0, projections: {} }) : null;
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
    const t0 = performance.now();
    const result = await generateGemma(active, model, {
        messages: [], signal, promptCache, kvLimit, maxTokens: options.maxTokens, gemmaHalfKv: options.half,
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
    const fresh = result.promptTokens - reused;
    const current = { ids, logits, hidden: promptCache.prefix.hidden };
    // Only keep the default warm output for each turn. No vocabulary-sized
    // arrays, user text or token IDs leave the worker.
    if (stage === "warmup" && variant.id === "default") references.set(turn, current);
    const comparison = stage === "cold" ? null : benchmarkComparison(references.get(turn), current);
    const { gpuBytes, gpuLimit, ramBytes, ramLimit, gpuReduced, ramReduced, monitorUnavailable, streamReduced } = cache.stats();
    const { residentLayers, decodeMode } = benchmarkDecode(result, model.layers.length);
    const headMs = tokenMs.length ? tokenMs[0] - (headStart - t0) : null;
    return { stage, round, variant: variant.id, turn, fresh, reused, batches, phases, result, residentLayers, decodeMode, tokenMs, elapsedMs,
        rates: benchmarkRates({ fresh, prefillMs, headMs, tokenMs }), comparison, optimizations,
        cache: { gpuBytes, gpuLimit, ramBytes, ramLimit, gpuReduced, ramReduced, monitorUnavailable, streamReduced } };
}

export async function runGemmaBenchmark(device, files, options, signal, send) {
    const { source, repeats, maxTokens, experiment, powerPreference } = options;
    if (!Number.isSafeInteger(maxTokens) || maxTokens < 1 || maxTokens > 512) throw new Error("Choose 1 to 512 output tokens.");
    const synthetic = source !== "model";
    if (!synthetic && !files?.length) throw new Error("Choose a local Gemma GGUF first.");
    send({ progress: "Preparing Gemma weights and prompts…" });
    const fixture = synthetic ? (await import("./gemma4-fixture.js")).makeGemmaFixture() : null;
    const model = await loadModel(fixture?.file ?? files, fixture?.shape);
    if (model.shape.family !== "gemma4") throw new Error("The benchmark requires Gemma 4 language weights.");
    signal.throwIfAborted();
    const tokenizer = createGemmaTokenizer(model);
    const prompts = benchmarkPrompts(tokenizer, options, model.shape.vocab, model.context, maxTokens);
    const available = synthetic ? null : await availableLocalRam(signal);
    const kvLimit = available === null ? 1024 ** 3 : Math.min(4 * 1024 ** 3, Math.floor(available / 4));
    const fileBytes = synthetic ? fixture.file.size : files.reduce((total, file) => total + file.size, 0);
    const budget = synthetic ? { gpuLimit: source === "full" ? 4 * MiB : source === "paged" ? 0 : 6144, ramLimit: 4 * MiB }
        : planWeightCache(fileBytes, available === null ? null : available - kvLimit, options.weightCache);
    const cache = createWeightCache(device, budget, {
        signal, measureRam: available === null ? undefined : () => availableLocalRam(signal),
    });
    const counters = benchmarkCounters(device, cache);
    const kernels = await createFlashKernels(device, signal, cache, {
        gemmaBenchmark: counters, gemmaTileLimit: synthetic ? 512 : Infinity,
    });
    kernels.gemmaAttention = await createGemmaAttention(device, signal);
    const info = device.adapterInfo ?? {};
    const adapter = Object.fromEntries(["vendor", "architecture", "description", "isFallbackAdapter",
        "subgroupMinSize", "subgroupMaxSize"].map((key) => [key, info[key]]));
    const rowLimit = kernels.gemmaPrefillRows ?? 32;
    const subgroups = device.features.has("subgroups");
    const { variants, skipped } = benchmarkVariants(experiment, rowLimit, counters.paths.packedFfn);
    const schedule = [...benchmarkSchedule(variants, repeats)];
    const turns = await Promise.all(prompts.map(async ({ turn, chat }) => ({
        turn, tokens: chat.ids.length, sha256: await promptHash(chat.ids),
    })));
    const total = schedule.length * turns.length;
    const header = {
        schema: "ds4web-gemma-benchmark/1", started: new Date().toISOString(), browser: navigator.userAgent,
        source, adapter, powerPreference, subgroups, paths: counters.paths, fileBytes, layers: model.layers.length,
        quantization: model.quantization, context: model.context,
        ffnGgmlTypes: [...new Set(model.layers.map((l) => l.tensor("ffn_gate").type))],
        precision: options.half ? "FP16" : "FP32", maxTokens, repeats, experiment, exact: options.exact,
        requestedCache: synthetic ? null : options.weightCache, budget, kvLimit, rowLimit,
        defaultStreamWindowBytes: weightUploadWindow / 2, variants, skipped, turns, total,
    };
    send({ benchmarkHeader: header });
    const runtime = { counters, cache, kernels, model, options, kvLimit, signal, references: new Map() };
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
            send({ benchmarkTrial: trial });
            completed++;
        }
    }
}
