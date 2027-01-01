// The default is shared by the resident decoder and its benchmark. Only
// benchmark variants supply an override. Positions are zero-based KV rows.
export const decodeTileRows = 32;
export const decodeTileThreshold = 128;
export const earlierDecodeThresholds = [32, 64, 96];

export function decodeTilePlan(plan, histories, heads, max, limit, requested) {
    const { capacity, pageRows, partialBytes } = plan;
    const threshold = earlierDecodeThresholds.includes(requested) ? requested : decodeTileThreshold;
    const tilePageBytes = partialBytes * (pageRows / decodeTileRows);
    const ringBytes = Math.max(0, ...histories.filter(({ window }) => window).map(({ width, window }) =>
        (width + 2) * heads * 4 * Math.ceil(Math.min(window, capacity) / decodeTileRows)));
    const tileScratchBytes = Math.max(ringBytes, Math.ceil(capacity / pageRows) * tilePageBytes);
    const tiled = capacity > threshold && pageRows % decodeTileRows === 0 && tileScratchBytes <= max &&
        histories.every(({ window }) => Math.ceil(Math.min(window || pageRows, capacity) / decodeTileRows) <= limit);
    return { threshold, tilePageBytes, tileScratchBytes, tiled };
}
