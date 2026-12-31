import { gemmaKvRowBytes, gemmaKvView } from "./gemma4-kv-format.js";

// Preserve the original checkpoint IDs. Tag both experimental paths
// separately from KV precision because GPU rounding can vary by adapter.
const fileName = "gemma4-12b-prefix-v1.bin";
const fp32Magic = 0x314b3447, fp16Magic = 0x324b3447;
const fusionFlag = 0x40000000, fourQueryFlag = 0x08000000;
const sizeLimit = 256 * 1024 ** 2;
const hashChunk = 16 * 1024 ** 2;
const text = new TextEncoder();

export async function gemmaFileKey(files, signal, onProgress) {
    const hashes = [];
    const total = files.reduce((sum, file) => sum + file.size, 0);
    let checked = 0;
    for (const file of files) {
        const pieces = [text.encode(JSON.stringify(file.size))];
        for (let start = 0; start < file.size; start += hashChunk) {
            signal?.throwIfAborted();
            const size = Math.min(hashChunk, file.size - start);
            const data = await file.slice(start, start + size).arrayBuffer();
            if (data.byteLength !== size) throw new Error("Gemma GGUF changed while verifying the disk checkpoint key.");
            pieces.push(await crypto.subtle.digest("SHA-256", data));
            checked += size;
            onProgress?.(checked, total);
        }
        hashes.push(await crypto.subtle.digest("SHA-256", await new Blob(pieces).arrayBuffer()));
    }
    return new Uint8Array(await crypto.subtle.digest("SHA-256", await new Blob(hashes).arrayBuffer()));
}

export function gemmaCheckpointLayout({ shape }, n, half = false) {
    let size = 40 + 4 * (n + shape.embedding);
    const segments = shape.sliding.map((local) => {
        const start = local ? Math.max(0, n - shape.window) : 0;
        const stride = 2 * shape.widths[+local] * shape.kvHeads[+local];
        const bytes = gemmaKvRowBytes({ stride, half }) * (n - start);
        size += bytes;
        return { start, bytes };
    });
    return { size, segments };
}

export function bindGemmaCheckpoint(directory, key, signal, { prefix = false, limit = sizeLimit } = {}) {
    limit = Math.min(limit, sizeLimit);
    // Defer the full model scan until a plausible hit or a fitting write.
    let verified;
    async function identity() {
        signal?.throwIfAborted();
        verified ??= typeof key === "function" ? key() : key;
        const bytes = await verified;
        signal?.throwIfAborted();
        if (!(bytes instanceof Uint8Array) || bytes.length !== 32) throw new Error("Invalid Gemma checkpoint identity.");
        return bytes;
    }
    async function open() {
        try {
            return await directory.getFileHandle(fileName);
        } catch (error) {
            if (error.name !== "NotFoundError") throw error;
            return null;
        }
    }
    return {
        saveLength(model, length, half) {
            if (gemmaCheckpointLayout(model, length, half).size <= limit) return length;
            if (!prefix) return 0;
            let low = 0, high = length - 1;
            while (low < high) {
                const mid = Math.ceil((low + high) / 2);
                if (gemmaCheckpointLayout(model, mid, half).size <= limit) low = mid;
                else high = mid - 1;
            }
            return low;
        },
        async read(model, ids, decoder) {
            signal?.throwIfAborted();
            const handle = await open();
            if (!handle) return null;
            const file = await handle.getFile();
            if (file.size < 40 || file.size > limit) throw new Error("Invalid Gemma KV checkpoint size.");
            const header = await file.slice(0, 40).arrayBuffer(), view = new DataView(header);
            const tag = view.getUint32(0, true), magic = tag & ~(fusionFlag | fourQueryFlag), half = magic === fp16Magic;
            if (!half && magic !== fp32Magic) throw new Error("Unknown Gemma KV checkpoint version.");
            if (half !== Boolean(decoder.histories[0].half) || Boolean(tag & fusionFlag) !== Boolean(decoder.fusePaged) ||
                Boolean(tag & fourQueryFlag) !== Boolean(decoder.fourQuery)) return null;
            const n = view.getUint32(4, true);
            if (!n || n > ids.length) return null;
            const { size, segments } = gemmaCheckpointLayout(model, n, half);
            if (size !== file.size) throw new Error("Truncated or incompatible Gemma KV checkpoint.");
            const prefix = new Uint32Array(await file.slice(40, 40 + n * 4).arrayBuffer());
            if (prefix.length !== n || prefix.some((id, i) => id !== ids[i])) return null;
            const expected = await identity();
            if (new Uint8Array(header, 8).some((byte, i) => byte !== expected[i])) return null;
            let offset = 40 + 4 * n;
            async function readFloats(bytes, packed = false) {
                signal?.throwIfAborted();
                const data = await file.slice(offset, offset + bytes).arrayBuffer();
                signal?.throwIfAborted();
                if (data.byteLength !== bytes) throw new Error("Truncated Gemma KV checkpoint.");
                offset += bytes;
                return gemmaKvView(data, 0, bytes, packed);
            }
            const hidden = await readFloats(model.shape.embedding * 4);
            for (const [i, { start, bytes }] of segments.entries()) {
                decoder.histories[i].restore(start, await readFloats(bytes, half), n);
            }
            return { position: n, hidden };
        },
        async write(model, ids, decoder, hidden) {
            const half = decoder.histories[0].half;
            const n = ids.length, { size, segments } = gemmaCheckpointLayout(model, n, half);
            if (!n || size > limit) return false;
            const header = new Uint8Array(40), view = new DataView(header.buffer);
            view.setUint32(0, (half ? fp16Magic : fp32Magic) |
                (decoder.fusePaged ? fusionFlag : 0) | (decoder.fourQuery ? fourQueryFlag : 0), true);
            view.setUint32(4, n, true);
            header.set(await identity(), 8);
            const handle = await directory.getFileHandle(fileName, { create: true });
            const writer = await handle.createWritable({ mode: "exclusive" });
            try {
                await writer.write(header);
                await writer.write(Uint32Array.from(ids));
                await writer.write(hidden);
                for (const [i, { start }] of segments.entries()) {
                    for (const [, rows] of decoder.histories[i].storageRange(start, n)) {
                        signal?.throwIfAborted();
                        await writer.write(rows);
                    }
                }
                signal?.throwIfAborted();
                await writer.close();
                return true;
            } catch (error) {
                await writer.abort();
                throw error;
            }
        },
    };
}

export async function openGemmaCheckpoint(key, signal, options) {
    if (!navigator.storage?.getDirectory) throw new Error("Browser-local disk storage is unavailable.");
    return bindGemmaCheckpoint(await navigator.storage.getDirectory(), key, signal, options);
}

export async function clearGemmaCheckpoint() {
    if (!navigator.storage?.getDirectory) throw new Error("Browser-local disk storage is unavailable.");
    try {
        await (await navigator.storage.getDirectory()).removeEntry(fileName);
    } catch (error) {
        if (error.name !== "NotFoundError") throw error;
    }
}
