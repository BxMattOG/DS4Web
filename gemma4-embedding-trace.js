// DevTools diagnostic. Exercise the GGUF reader at the 12B embedding width
// with a disposable file, independently of GPU and transformer timings.
import { fixtureGguf, fixtureRandom, packedWeights } from "./flash-fixture.js";
import { Q4_0, Q8_0 } from "./flash-kernels.js";
import { loadModel } from "./flash-weights.js";
import { gemmaEmbeddingReads, gemmaPrefillEmbeddings } from "./gemma4-engine.js";
import { makeGemmaFixture } from "./gemma4-fixture.js";
import { createGemmaDecoder } from "./gemma4-layer.js";
import { createGemmaTokenizer } from "./gemma4-tokenizer.js";
import { gemmaShape } from "./gemma4-weights.js";
import { readGguf } from "./gguf.js";
import { bindWeights, weightLayout } from "./weight-layout.js";

export async function traceGemmaEmbeddings({ q8 = false, runs = 12 } = {}) {
    if (!Number.isSafeInteger(runs) || runs < 1) throw new Error("Choose a positive run count.");
    const fixture = makeGemmaFixture();
    const tokenizer = createGemmaTokenizer(await loadModel(fixture.file, fixture.shape));
    const repeated = tokenizer.chat([{ role: "user", content: "hello ".repeat(24) }], false).ids;
    const unique = Array.from({ length: 96 }, (_, i) => (101 * i + 17) % 1024);
    const layout = weightLayout("token_embd", "token_embd.weight", q8 ? Q8_0 : Q4_0, [gemmaShape.embedding, 1024]);
    const file = fixtureGguf([layout], [packedWeights(layout, fixtureRandom())]);
    const root = await navigator.storage.getDirectory(), name = "gemma-embedding-" + crypto.randomUUID() + ".gguf";
    const handle = await root.getFileHandle(name, { create: true });
    try {
        const writer = await handle.createWritable();
        await writer.write(file);
        await writer.close();
        const { tensors } = await readGguf(await handle.getFile(), [layout]);
        const head = bindWeights(tensors, [layout], "Gemma embedding trace");
        const decoder = createGemmaDecoder({}, { head, shape: gemmaShape });
        const tensor = head.tensor(layout.id), read = tensor.readRows;
        let reads, active, peak;
        tensor.readRows = async (start, count) => {
            reads++;
            peak = Math.max(peak, ++active);
            try { return await read(start, count); }
            finally { active--; }
        };
        const results = [], media = new Map(), signal = new AbortController().signal;
        const modes = ["serial", "deduplicated", "parallel"];
        for (const batch of [32, 96]) {
            for (const ids of [repeated, unique.slice(0, batch)]) {
                const batches = [];
                let distinct = 0;
                for (let start = 0; start < ids.length; start += batch) {
                    const tokens = ids.slice(start, start + batch);
                    batches.push({ tokens, positions: tokens.map((_, i) => start + i) });
                    distinct += new Set(tokens).size;
                }
                let reference;
                for (let run = 0; run <= runs; run++) {
                    for (let i = 0; i < modes.length; i++) {
                        const mode = modes[(i + run) % modes.length], rows = [];
                        reads = active = peak = 0;
                        const start = performance.now();
                        for (const { tokens, positions } of batches) {
                            if (mode === "parallel") {
                                rows.push(...await gemmaPrefillEmbeddings(decoder, tokens, positions, media, signal));
                            } else {
                                const cache = new Map();
                                for (const id of tokens) {
                                    if (mode === "serial") rows.push(await decoder.begin(id));
                                    else {
                                        if (!cache.has(id)) cache.set(id, await decoder.begin(id));
                                        rows.push(cache.get(id));
                                    }
                                }
                            }
                        }
                        const ms = performance.now() - start;
                        reference ??= rows;
                        if (rows.length !== ids.length || rows.some((row, j) => row.some((x, k) => x !== reference[j][k]))) {
                            throw new Error("Gemma embedding values or row order changed.");
                        }
                        if (reads !== (mode === "serial" ? ids.length : distinct) || active ||
                            peak !== (mode === "parallel" ? gemmaEmbeddingReads : 1)) {
                            throw new Error("Unexpected Gemma embedding traffic.");
                        }
                        results.push({ run, mode, batch, tokens: ids.length, reads, bytes: reads * layout.stride, peak, ms });
                    }
                }
            }
        }
        return results;
    } finally {
        await root.removeEntry(name);
    }
}
