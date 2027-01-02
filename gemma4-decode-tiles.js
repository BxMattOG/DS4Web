// The default is shared by the resident decoder and its benchmark. Only
// benchmark variants supply an override. Positions are zero-based KV rows.
export const decodeTileRows = 32;
// Keep the comparison windows and the pre-128 activity counter stable across default changes.
export const decodeTileReference = 128;
export const decodeTileThresholds = [32, 64, 96, decodeTileReference];

// Hardware benefited from earlier tiles. Software adapters can spend more
// time on the extra dispatch and merge than they save on the shorter scans.
export function defaultDecodeTileThreshold(adapter) {
    return adapter?.isFallbackAdapter ? decodeTileReference : 32;
}

export function decodeTilePlan(plan, histories, heads, max, limit, requested, adapter) {
    const { capacity, pageRows, partialBytes } = plan;
    const threshold = decodeTileThresholds.includes(requested) ? requested : defaultDecodeTileThreshold(adapter);
    const tilePageBytes = partialBytes * (pageRows / decodeTileRows);
    const ringBytes = Math.max(0, ...histories.filter(({ window }) => window).map(({ width, window }) =>
        (width + 2) * heads * 4 * Math.ceil(Math.min(window, capacity) / decodeTileRows)));
    const tileScratchBytes = Math.max(ringBytes, Math.ceil(capacity / pageRows) * tilePageBytes);
    const tiled = capacity > threshold && pageRows % decodeTileRows === 0 && tileScratchBytes <= max &&
        histories.every(({ window }) => Math.ceil(Math.min(window || pageRows, capacity) / decodeTileRows) <= limit);
    return { threshold, tilePageBytes, tileScratchBytes, tiled };
}
