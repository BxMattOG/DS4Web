import { uploadStorageInput, uploadStorageInputs, WebGpuMemoryError, wordBytes } from "./gpu-dispatch.js";

const gib = 1024 ** 3;
export const weightUploadWindow = 32 * 1024 ** 2;
const expert = /(?:^|\.)ffn_(?:gate|up|down)_exps(?:\.|$)/;

export function planWeightCache(fileBytes, available, { gpuGiB = null, ramGiB = null } = {}) {
    if (!Number.isSafeInteger(fileBytes) || fileBytes < 0 ||
        (available !== null && (!Number.isSafeInteger(available) || available < 0))) {
        throw new Error("Invalid weight file or available-memory size.");
    }
    for (const value of [gpuGiB, ramGiB]) {
        if (value !== null && (!Number.isFinite(value) || value < 0)) throw new Error("Invalid weight cache budget.");
    }
    const reserve = available === null ? 0 : Math.max(2 * gib, Math.ceil(0.15 * available));
    const usable = available === null ? Infinity : Math.max(0, available - reserve);
    // The adapter reports allocation limits, not free VRAM. Count GPU buffers against RAM too.
    const autoGpu = available === null ? gib / 4 : Math.min(2 * gib, Math.floor(usable / 8));
    const gpuLimit = Math.min(fileBytes, usable, gpuGiB === null ? autoGpu : Math.floor(gpuGiB * gib));
    const ramLimit = Math.min(fileBytes, usable - gpuLimit,
        ramGiB === null ? (available === null ? 0 : Infinity) : Math.floor(ramGiB * gib));
    return { gpuLimit, ramLimit, reserve };
}

export async function availableLocalRam(signal) {
    const url = new URL("./ram-budget.json", import.meta.url);
    if (!["127.0.0.1", "localhost", "[::1]"].includes(url.hostname)) return null;
    let response;
    try {
        const timeout = AbortSignal.timeout(1500);
        response = await fetch(url, { cache: "no-store", credentials: "omit",
            signal: signal ? AbortSignal.any([signal, timeout]) : timeout });
    } catch (error) {
        signal?.throwIfAborted();
        if (error instanceof TypeError || error.name === "TimeoutError") return null;
        throw error;
    }
    if (response.status === 404) return null;
    if (!response.ok) throw new Error(`Local memory probe failed (HTTP ${response.status}).`);
    const { availableBytes } = await response.json();
    if (!Number.isSafeInteger(availableBytes) || availableBytes < 0) throw new Error("Invalid local memory probe response.");
    return availableBytes;
}

function weightPool(limit, dispose = () => {}) {
    const resident = new Map(), routed = new Map();
    let bytes = 0, residentBytes = 0;
    function evict(entries) {
        const [key, entry] = entries.entries().next().value;
        entries.delete(key);
        bytes -= entry.size;
        if (entries === resident) residentBytes -= entry.size;
        dispose(entry.value);
    }
    const fitsDense = (size) => size <= limit - residentBytes;
    return {
        get bytes() { return bytes; },
        get limit() { return limit; },
        hasDense(key) { return resident.has(key); },
        fitsDense,
        get(key, sticky) {
            const entries = sticky ? resident : routed, entry = entries.get(key);
            if (!entry) return undefined;
            entries.delete(key);
            entries.set(key, entry);
            return entry.value;
        },
        makeRoom(size) {
            // Avoid scan thrashing: a fresh dense tile can replace experts, not other resident weights.
            if (!fitsDense(size)) return false;
            while (bytes + size > limit) evict(routed);
            return true;
        },
        add(key, sticky, size, value) {
            (sticky ? resident : routed).set(key, { size, value });
            bytes += size;
            if (sticky) residentBytes += size;
        },
        shrink(next) {
            limit = Math.min(limit, Math.max(0, next));
            while (bytes > limit) evict(routed.size ? routed : resident);
        },
    };
}

async function readTile(tensor, start, count, size) {
    const packed = await tensor.readRows(start, count);
    if (packed.byteLength !== size) throw new Error("Truncated projection tile.");
    return packed;
}

export async function withWeightTile(cache, tensor, start, count, size, signal, dispatch) {
    if (cache) return cache.use(tensor, start, count, size, dispatch);
    const packed = await readTile(tensor, start, count, size);
    signal?.throwIfAborted();
    return dispatch(packed);
}

export function createWeightCache(device, { gpuLimit, ramLimit, reserve = 0 }, {
    signal, measureRam, streamWindowBytes = weightUploadWindow / 2,
} = {}) {
    const gpu = weightPool(gpuLimit, (buffer) => buffer.destroy());
    const ram = weightPool(ramLimit);
    const identities = new WeakMap();
    let nextId = 0, nextCheck = performance.now() + 2000, gpuHits = 0, ramHits = 0, fileBytes = 0;
    let gpuReduced = false, ramReduced = false, monitorUnavailable = false;
    const windowBytes = Math.floor(Math.min(weightUploadWindow / 2, streamWindowBytes) / 4) * 4;
    let streamBytes = 0, streamWindows = 0, streamFences = 0, streamWaits = 0, streamWaitMs = 0, streamReduced = false;

    async function checkMemory() {
        if (!measureRam || performance.now() < nextCheck || (!gpu.limit && !ram.limit)) return;
        nextCheck = performance.now() + 2000;
        const available = await measureRam();
        if (available === null) {
            monitorUnavailable = true;
            gpu.shrink(gpu.bytes);
            ram.shrink(ram.bytes);
            measureRam = null;
            return;
        }
        const room = available - reserve;
        const previousRam = ram.limit, previousGpu = gpu.limit;
        if (room < 0) {
            const gpuDeficit = Math.max(0, -room - ram.bytes);
            ram.shrink(ram.bytes + room);
            gpu.shrink(gpu.bytes - gpuDeficit);
        } else {
            const gpuGrowth = Math.min(room, gpu.limit - gpu.bytes);
            gpu.shrink(gpu.bytes + gpuGrowth);
            ram.shrink(ram.bytes + room - gpuGrowth);
        }
        ramReduced ||= ram.limit < previousRam || gpu.limit < previousGpu;
    }

    function dropGpuWeights() {
        gpuReduced = true;
        gpu.shrink(0);
    }

    function findResident(tensor, rows, tile, stride) {
        const base = tensor.cacheBase ?? tensor;
        const id = identities.get(base);
        if (id === undefined || rows * stride > gpu.bytes) return null;
        const weights = [], sticky = !expert.test(base.name ?? "");
        for (let start = 0; start < rows; start += tile) {
            const count = Math.min(tile, rows - start);
            const buffer = gpu.get(`${id}:${start + (tensor.cacheRowOffset ?? 0)}:${count}`, sticky);
            if (!buffer) return null;
            weights.push(buffer);
        }
        return weights;
    }

    function coldDenseRange({ tensor, rows, tile, stride }, first, last, reserved = 0) {
        if (!gpu.limit) return null;
        const base = tensor.cacheBase ?? tensor;
        if (expert.test(base.name ?? "")) return null;
        const start = first * tile, end = Math.min(last * tile, rows);
        const size = (end - start) * stride;
        const room = gpu.limit - gpu.bytes - reserved;
        if (size > weightUploadWindow || size > room) return null;
        if (!identities.has(base)) identities.set(base, nextId++);
        const id = identities.get(base), slices = [];
        let paddedBytes = 0;
        for (let row = start; row < end; row += tile) {
            const count = Math.min(tile, end - row), bytes = count * stride;
            const key = `${id}:${row + (tensor.cacheRowOffset ?? 0)}:${count}`;
            if (gpu.get(key, true) || ram.get(key, true)) return null;
            paddedBytes += wordBytes(bytes);
            slices.push({ key, bytes, offset: (row - start) * stride });
        }
        return paddedBytes <= room ? { tensor, start, count: end - start, size, slices, paddedBytes } : null;
    }

    async function readColdDense({ tensor, start, count, size }) {
        const slab = await readTile(tensor, start, count, size);
        fileBytes += size;
        return slab;
    }

    // Only stream dense tiles that neither hit nor fit the GPU cache. Preserve
    // individual tile keys and leave all cache mutations to the consumer.
    const stream = {
        get windowBytes() {
            if (streamReduced || gpuReduced || ramReduced || monitorUnavailable) return 0;
            return windowBytes;
        },
        prefetch(plan, first, limit, alignment) {
            signal?.throwIfAborted();
            limit = Math.min(limit, stream.windowBytes);
            if (!(limit > 0)) return null;
            const { tensor, tile, rows, stride } = plan, base = tensor.cacheBase ?? tensor;
            if (expert.test(base.name ?? "")) return null;
            if (!identities.has(base)) identities.set(base, nextId++);
            const id = identities.get(base), slices = [], start = first * tile;
            let size = 0, fromRam;
            for (let row = start; row < rows; row += tile) {
                const count = Math.min(rows - row, tile), bytes = count * stride;
                const offset = Math.ceil(size / alignment) * alignment;
                if (offset + wordBytes(bytes) > limit || gpu.fitsDense(wordBytes(bytes))) break;
                const key = `${id}:${row + (tensor.cacheRowOffset ?? 0)}:${count}`;
                if (gpu.hasDense(key)) break;
                const cached = ram.hasDense(key);
                // A window comes entirely from RAM or from a single contiguous file read.
                fromRam ??= cached;
                if (cached !== fromRam) break;
                slices.push({ key, bytes, offset });
                size = offset + wordBytes(bytes);
            }
            if (!slices.length) return null;
            const last = first + slices.length, count = Math.min(rows, last * tile) - start;
            const bytes = count * stride;
            // A cancellation or a failed submission can abandon the one future read.
            const ready = fromRam ? null : readColdDense({ tensor, start, count, size: bytes })
                .then((slab) => ({ slab }), (error) => ({ error }));
            return { plan, first, last, bytes, slices, ready };
        },
        async take({ slices, ready, bytes }) {
            signal?.throwIfAborted();
            await checkMemory();
            signal?.throwIfAborted();
            if (!stream.windowBytes) return false;
            if (!ready) {
                for (const slice of slices) slice.data = ram.get(slice.key, true);
                ramHits += bytes;
                return true;
            }
            const result = await ready;
            signal?.throwIfAborted();
            if ("error" in result) throw result.error;
            let at = 0;
            for (const slice of slices) {
                slice.data = result.slab.subarray(at, at + slice.bytes);
                at += slice.bytes;
                // Never pin the entire file window for a single cached tile.
                if (ram.makeRoom(slice.bytes)) {
                    const owned = slice.data.buffer.byteLength === slice.bytes ? slice.data : slice.data.slice();
                    ram.add(slice.key, true, slice.bytes, owned);
                }
            }
            return true;
        },
        submitted(bytes, waitMs, checkpoint) {
            streamBytes += bytes;
            streamWindows++;
            if (checkpoint) streamFences++;
            if (waitMs !== undefined) {
                streamWaits++;
                streamWaitMs += waitMs;
            }
        },
        disable() { streamReduced = true; },
    };

    return {
        stream,
        releaseGpu() {
            if (!gpu.bytes) return false;
            dropGpuWeights();
            return true;
        },
        async useResident(tensor, rows, tile, stride, submit) {
            signal?.throwIfAborted();
            await checkMemory();
            signal?.throwIfAborted();
            const weights = findResident(tensor, rows, tile, stride);
            if (!weights) return false;
            // Submit synchronously, before another cache operation can release a buffer.
            submit(weights);
            gpuHits += rows * stride;
            return true;
        },
        async useResidentBatch(plans, submit, scans = 1) {
            signal?.throwIfAborted();
            await checkMemory();
            signal?.throwIfAborted();
            let bytes = 0;
            const weights = [];
            for (const { tensor, rows, tile, stride } of plans) {
                const buffers = findResident(tensor, rows, tile, stride);
                if (!buffers) return false;
                weights.push(buffers);
                bytes += rows * stride;
            }
            // A check without a submit does not count as weight traffic.
            if (submit) {
                submit(weights);
                gpuHits += bytes * scans;
            }
            return true;
        },
        prefetchColdDense(plan, first, last, reserved = 0) {
            signal?.throwIfAborted();
            const range = coldDenseRange(plan, first, last, reserved);
            if (!range) return null;
            // Resolve later on the consumer; an abort may make this read unnecessary.
            const ready = readColdDense(range).then((slab) => ({ slab }), (error) => ({ error }));
            return { plan, first, last, ready, paddedBytes: range.paddedBytes };
        },
        async useColdDense(plan, first, last, submit, prefetched) {
            if (last - first < 2 && !prefetched) return false;
            signal?.throwIfAborted();
            await checkMemory();
            signal?.throwIfAborted();
            const range = coldDenseRange(plan, first, last);
            if (!range) return false;
            if (prefetched && (prefetched.plan !== plan || prefetched.first !== first || prefetched.last !== last)) {
                throw new Error("Mismatched prefetched weight range.");
            }

            const result = prefetched ? await prefetched.ready : { slab: await readColdDense(range) };
            if ("error" in result) throw result.error;
            signal?.throwIfAborted();
            const { slices } = range;
            const inputs = slices.map(({ bytes, offset }) => result.slab.subarray(offset, offset + bytes));
            for (const [i, { key, bytes }] of slices.entries()) {
                // Independently owned RAM tiles keep eviction accounting exact.
                if (ram.makeRoom(bytes)) ram.add(key, true, bytes, inputs[i].slice());
            }
            let buffers;
            try {
                buffers = await uploadStorageInputs(device, inputs);
            } catch (error) {
                if (!(error instanceof WebGpuMemoryError)) throw error;
                dropGpuWeights();
                return false;
            }
            for (const [i, { key, bytes }] of slices.entries()) gpu.add(key, true, wordBytes(bytes), buffers[i]);
            signal?.throwIfAborted();
            submit(buffers);
            return true;
        },
        async use(tensor, start, count, size, dispatch) {
            signal?.throwIfAborted();
            await checkMemory();
            signal?.throwIfAborted();
            const base = tensor.cacheBase ?? tensor;
            if (!identities.has(base)) identities.set(base, nextId++);
            const key = `${identities.get(base)}:${start + (tensor.cacheRowOffset ?? 0)}:${count}`;
            const sticky = !expert.test(base.name ?? "");
            let buffer = gpu.get(key, sticky);
            if (buffer) {
                try {
                    const result = await dispatch(buffer);
                    gpuHits += size;
                    return result;
                } catch (error) {
                    if (!(error instanceof WebGpuMemoryError)) throw error;
                    dropGpuWeights();
                }
            }
            let bytes = ram.get(key, sticky);
            if (bytes) ramHits += size;
            else {
                bytes = await readTile(tensor, start, count, size);
                fileBytes += size;
                signal?.throwIfAborted();
                if (ram.makeRoom(size)) ram.add(key, sticky, size, bytes);
            }
            const paddedSize = wordBytes(size);
            if (gpu.makeRoom(paddedSize)) {
                try {
                    buffer = await uploadStorageInput(device, bytes);
                    gpu.add(key, sticky, paddedSize, buffer);
                } catch (error) {
                    if (!(error instanceof WebGpuMemoryError)) throw error;
                    dropGpuWeights();
                    buffer = undefined;
                }
            } else buffer = undefined;
            signal?.throwIfAborted();
            try {
                return await dispatch(buffer ?? bytes);
            } catch (error) {
                if (!(error instanceof WebGpuMemoryError) || !gpu.bytes) throw error;
                dropGpuWeights();
                signal?.throwIfAborted();
                return dispatch(bytes);
            }
        },
        stats() {
            return { gpuBytes: gpu.bytes, ramBytes: ram.bytes, gpuHits, ramHits, fileBytes,
                gpuLimit: gpu.limit, ramLimit: ram.limit, gpuReduced, ramReduced, monitorUnavailable,
                streamBytes, streamWindows, streamFences, streamWaits, streamWaitMs, streamReduced };
        },
    };
}

export function weightSize(bytes) {
    return bytes >= gib ? `${(bytes / gib).toFixed(2)} GiB` : `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
}
