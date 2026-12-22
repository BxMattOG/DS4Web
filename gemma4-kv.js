const fileName = "gemma4-12b-prefix-v1.bin";
const magic = 0x314b3447;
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

export function bindGemmaCheckpoint(directory, key, signal) {
    function layout(model, n) {
        const segments = model.shape.sliding.map((local) => ({
            start: local ? Math.max(0, n - model.shape.window) : 0,
            stride: 2 * model.shape.widths[+local] * model.shape.kvHeads[+local],
        }));
        let size = 40 + 4 * (n + model.shape.embedding);
        for (const segment of segments) {
            segment.bytes = 4 * (n - segment.start) * segment.stride;
            size += segment.bytes;
        }
        return { size, segments };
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
        async read(model, ids, decoder) {
            const handle = await open();
            if (!handle) return null;
            const file = await handle.getFile();
            if (file.size < 40 || file.size > sizeLimit) throw new Error("Invalid Gemma KV checkpoint size.");
            const header = await file.slice(0, 40).arrayBuffer(), view = new DataView(header);
            if (view.getUint32(0, true) !== magic) throw new Error("Unknown Gemma KV checkpoint version.");
            if (new Uint8Array(header, 8).some((byte, i) => byte !== key[i])) return null;
            const n = view.getUint32(4, true);
            if (!n || n > ids.length) return null;
            const { size, segments } = layout(model, n);
            if (size !== file.size) throw new Error("Truncated or incompatible Gemma KV checkpoint.");
            const prefix = new Uint32Array(await file.slice(40, 40 + n * 4).arrayBuffer());
            if (prefix.some((id, i) => id !== ids[i])) return null;
            let offset = 40 + 4 * n;
            async function readFloats(bytes) {
                signal?.throwIfAborted();
                const data = new Float32Array(await file.slice(offset, offset + bytes).arrayBuffer());
                if (data.byteLength !== bytes || data.some((v) => !Number.isFinite(v))) throw new Error("Invalid Gemma KV checkpoint floats.");
                offset += bytes;
                return data;
            }
            const hidden = await readFloats(model.shape.embedding * 4);
            for (const [i, { start, bytes }] of segments.entries()) {
                decoder.histories[i].restore(start, await readFloats(bytes), n);
            }
            return { position: n, hidden };
        },
        async write(model, ids, decoder, hidden) {
            const n = ids.length, { size, segments } = layout(model, n);
            if (size > sizeLimit) return false;
            const header = new Uint8Array(40), view = new DataView(header.buffer);
            view.setUint32(0, magic, true);
            view.setUint32(4, n, true);
            header.set(key, 8);
            const handle = await directory.getFileHandle(fileName, { create: true });
            const writer = await handle.createWritable({ mode: "exclusive" });
            try {
                await writer.write(header);
                await writer.write(Uint32Array.from(ids));
                await writer.write(hidden);
                for (const [i, { start }] of segments.entries()) {
                    for (const [, rows] of decoder.histories[i].range(start, n)) {
                        signal?.throwIfAborted();
                        await writer.write(rows);
                    }
                }
                await writer.close();
                return true;
            } catch (error) {
                await writer.abort();
                throw error;
            }
        },
    };
}

export async function openGemmaCheckpoint(key, signal) {
    if (!navigator.storage?.getDirectory) throw new Error("Browser-local disk storage is unavailable.");
    return bindGemmaCheckpoint(await navigator.storage.getDirectory(), key, signal);
}

export async function clearGemmaCheckpoint() {
    if (!navigator.storage?.getDirectory) throw new Error("Browser-local disk storage is unavailable.");
    try {
        await (await navigator.storage.getDirectory()).removeEntry(fileName);
    } catch (error) {
        if (error.name !== "NotFoundError") throw error;
    }
}
