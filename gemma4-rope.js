// Preserve double precision until a rotated CPU value is stored in its
// float32 row. Only the GPU upload rounds the sine and cosine themselves.
export function gemmaRotationTable(frequencies, positions) {
    const data = new Float64Array(2 * frequencies.length * positions.length);
    let at = 0;
    for (const position of positions) {
        for (let i = 0; i < frequencies.length; i++) {
            const angle = position * frequencies[i];
            data[at++] = Math.cos(angle);
            data[at++] = Math.sin(angle);
        }
    }
    return data;
}

// One decoder has one inverse-frequency vector for each attention schedule.
// Retain only the current batch, including its absolute (possibly rewound) positions.
export function createGemmaRotations() {
    const tables = new Map();
    let batch;
    function clear() {
        tables.clear();
        batch = undefined;
    }
    function get(frequencies, positions) {
        if (batch?.length !== positions.length || !positions.every((p, i) => p === batch[i])) {
            tables.clear();
            batch = positions.slice();
        }
        if (!tables.has(frequencies)) {
            const data = gemmaRotationTable(frequencies, batch);
            tables.set(frequencies, { batch, data });
        }
        return tables.get(frequencies);
    }
    return { get, clear };
}

export function rotateGemmaRow(row, width, phases, index) {
    const half = width / 2, base = index * width;
    for (let i = 0; i < half; i++) {
        const cos = phases[base + 2 * i], sin = phases[base + 2 * i + 1];
        for (let start = 0; start < row.length; start += width) {
            const lo = start + i, hi = lo + half, a = row[lo], b = row[hi];
            row[lo] = a * cos - b * sin;
            row[hi] = b * cos + a * sin;
        }
    }
    return row;
}

// A fused group can span several layers and a batch can span several groups.
// Keep the two read-only buffers checked out of scratch across submissions.
export function createGemmaRotationBuffers(device, pool) {
    const buffers = new Map();
    let batch;
    function clear() {
        for (const buffer of buffers.values()) buffer.destroy();
        buffers.clear();
        batch = undefined;
    }
    function forBatch(positions) {
        // Called before encoding the first layer, after the previous readback.
        if (batch !== positions) {
            for (const buffer of buffers.values()) pool.release(buffer);
            buffers.clear();
            batch = positions;
        }
        return (table) => {
            if (table.batch !== batch) throw new Error("Mixed Gemma positions in one fused batch.");
            if (!buffers.has(table)) {
                const data = new Float32Array(table.data);
                const buffer = pool.take(data.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
                buffers.set(table, buffer);
                device.queue.writeBuffer(buffer, 0, data);
            }
            return buffers.get(table);
        };
    }
    return { forBatch, clear };
}
