// DevTools checkpoint benchmark. Use a disposable directory and synthetic KV.
// Optional control is bindGemmaCheckpoint from the base revision.
import { createGemmaHistory } from "./gemma4-attention.js";
import { bindGemmaCheckpoint, gemmaCheckpointLayout } from "./gemma4-kv.js";
import { gemmaShape as shape } from "./gemma4-weights.js";

function histories(half) {
    return shape.sliding.map((local) => createGemmaHistory(shape.widths[+local], shape.kvHeads[+local],
        local ? shape.window : 0, half));
}

export async function traceGemmaCheckpoints({ control, tokens = 128, runs = 6 } = {}) {
    const model = { shape };
    if (!Number.isSafeInteger(tokens) || tokens < 1 || !Number.isSafeInteger(runs) || runs < 1 ||
        gemmaCheckpointLayout(model, tokens).size > 256 * 1024 ** 2) {
        throw new Error("Choose a positive number of runs and 1–390 tokens to fit both checkpoint formats.");
    }
    const ids = Uint32Array.from({ length: tokens }, (_, i) => i);
    const hidden = Float32Array.from({ length: shape.embedding }, (_, i) => Math.cos(i));
    const key = new Uint8Array(32).fill(42);
    const data = [false, true].map((half) => {
        const pages = histories(half);
        for (const [layer, h] of pages.entries()) {
            const row = Float32Array.from({ length: h.stride }, (_, i) => Math.sin(i + layer));
            for (let i = 0; i < tokens; i++) {
                row[0] = i / tokens;
                h.append(i, row.subarray(0, h.stride / 2), row.subarray(h.stride / 2));
            }
        }
        return { histories: pages };
    });
    const root = await navigator.storage.getDirectory(), name = `gemma-kv-trace-${crypto.randomUUID()}`;
    const dir = await root.getDirectoryHandle(name, { create: true });
    const results = [];
    try {
        const cases = [["FP32", false, bindGemmaCheckpoint], ["FP16", true, bindGemmaCheckpoint]];
        if (control) cases.unshift(["base FP32", false, control]);
        for (let run = 0; run <= runs; run++) {
            for (const [format, half, bind] of run % 2 ? cases : [...cases].reverse()) {
                const checkpoint = bind(dir, key), source = data[+half], target = { histories: histories(half) };
                const start = performance.now();
                if (!await checkpoint.write(model, ids, source, hidden)) throw new Error("Checkpoint write skipped.");
                const written = performance.now();
                const restored = await checkpoint.read(model, ids, target);
                const end = performance.now();
                const { size } = gemmaCheckpointLayout(model, tokens, half);
                const file = await (await dir.values().next()).value.getFile();
                if (file.size !== size || restored?.position !== tokens || restored.hidden.some((x, i) => x !== hidden[i])) {
                    throw new Error("Checkpoint metadata or hidden state changed.");
                }
                for (const [i, h] of target.histories.entries()) {
                    const expected = source.histories[i].storageRange(0, tokens);
                    for (const [, values] of h.storageRange(0, tokens)) {
                        const [, previous] = expected.next().value;
                        for (let j = 0; j < values.length; j++) {
                            if (values[j] !== previous[j]) throw new Error("Checkpoint changed a KV component.");
                        }
                    }
                }
                results.push({ run, format, tokens, bytes: size, writeMs: written - start, readMs: end - written });
            }
        }
        return results;
    } finally {
        await root.removeEntry(name, { recursive: true });
    }
}
