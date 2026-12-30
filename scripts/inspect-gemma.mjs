import { open } from "node:fs/promises";
import { BF16, F16, F32, Q4_0, Q8_0, flashRowBytes } from "../flash-kernels.js";
import { loadModel } from "../flash-weights.js";
import { gemmaKvBytes } from "../gemma4-attention.js";
import { gemmaPrefillRows } from "../gemma4-layer.js";
import { gemmaLayouts, gemmaName, gemmaShape } from "../gemma4-weights.js";

const formats = new Map([[Q4_0, "Q4_0"], [Q8_0, "Q8_0"], [F16, "F16"], [BF16, "BF16"], [F32, "F32"]]);
const mib = (bytes) => (bytes / 1024 ** 2).toFixed(1);
const gib = (bytes) => (bytes / 1024 ** 3).toFixed(3);

// Count one target forward pass, including the output head once even when embeddings are tied.
function projections(model, uniformType) {
    const { layers, head } = gemmaLayouts(gemmaShape);
    const types = new Set();
    const prefixLimits = [256, 1024, 2048];
    let packed = true;
    function size(spec, weights) {
        const type = uniformType ?? weights.tensor(spec.id).type;
        types.add(type);
        packed &&= type === Q4_0 || type === Q8_0;
        return flashRowBytes(type, spec.dims[0]) * spec.dims[1];
    }
    let attention = 0, ffn = 0;
    const prefixBytes = [];
    for (const [i, layer] of layers.entries()) {
        for (const spec of layer) {
            if (spec.dims.length !== 2) continue;
            const bytes = size(spec, model?.layers[i]);
            if (spec.id.startsWith("ffn_")) ffn += bytes;
            else attention += bytes;
        }
        if (packed) prefixBytes.push(attention + ffn);
    }
    const output = size(head.find(({ id }) => id === (model?.tied === false ? "output" : "token_embd")), model?.head);
    const total = attention + ffn + output;
    console.log(`${[...types].map((t) => formats.get(t)).join(" + ")}   ${gib(total)} GiB (${total} bytes)`);
    console.log(`  Attention ${mib(attention)} MiB, feed-forward ${mib(ffn)} MiB, output ${mib(output)} MiB`);
    console.log(`  Fully resident decode formats ${packed ? "eligible" : "ineligible"}.`);
    const estimates = prefixLimits.map((limit) => {
        const count = prefixBytes.filter((bytes) => bytes <= limit * 1024 ** 2).length;
        return `${count}/${layers.length} at ${limit} MiB`;
    });
    console.log(`  Maximum leading layers by weight size alone — ${estimates.join(", ")}`);
}

// Node's file-backed Blob can truncate sizes at 4 GiB. Keep offsets as safe integers
// and let the existing GGUF reader request only the directory ranges it needs.
async function readModel(paths) {
    const handles = [], files = [];
    try {
        for (const path of paths) {
            const handle = await open(path, "r");
            handles.push(handle);
            const { size } = await handle.stat();
            files.push({
                size,
                slice(start, end) {
                    return {
                        async arrayBuffer() {
                            const data = new Uint8Array(end - start);
                            let offset = 0;
                            while (offset < data.length) {
                                const { bytesRead } = await handle.read(data, offset, data.length - offset, start + offset);
                                if (!bytesRead) throw new Error("Unexpected end of GGUF file.");
                                offset += bytesRead;
                            }
                            return data.buffer;
                        },
                    };
                },
            });
        }
        // Only inspect tensor descriptors after closing the files.
        return await loadModel(files);
    } finally {
        await Promise.all(handles.map((handle) => handle.close()));
    }
}

async function inspect(paths) {
    if (paths.length) {
        const model = await readModel(paths);
        if (model.shape.family !== "gemma4") throw new Error(`Expected ${gemmaName} language weights.`);
        console.log(`${model.name} · ${model.tied ? "tied" : "separate"} output head · ${paths.length} GGUF file(s)`);
        projections(model);
    } else {
        console.log(`${gemmaName} · hypothetical uniform projection formats`);
        for (const type of formats.keys()) projections(null, type);
    }
    console.log("Resident decode also needs complete GPU cache hits, compatible device limits and space for GPU KV.");
    console.log("\nHost KV estimate for text (prompt + maximum new tokens)");
    for (const tokens of [128, 512, 1024, 2048, 4096, 8192, 16384, gemmaShape.context]) {
        const cost = (half, rows = gemmaPrefillRows) => mib(gemmaKvBytes(gemmaShape, tokens, rows, half));
        const extra = cost(false) === cost(false, 192) ? "" :
            `  (160/192 rows use ${cost(false, 192)} MiB FP32  ${cost(true, 192)} MiB FP16)`;
        console.log(`  ${String(tokens).padStart(6)} tokens  ${cost(false)} MiB FP32  ${cost(true)} MiB FP16${extra}`);
    }
    console.log("Excludes rewind reserves, GPU KV, scratch, model metadata and other runtime allocations.");
}

inspect(process.argv.slice(2)).catch((error) => {
    console.error(`Cannot inspect Gemma weights: ${error.message}`);
    process.exitCode = 1;
});
