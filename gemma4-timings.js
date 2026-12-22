// Worker wall time. These observations never submit work or wait on the GPU.
export function createGemmaTimings(started, now = () => performance.now()) {
    let prefillStart, prefillMs, reused, first, second, last;
    const ms = (duration) => `${duration.toFixed(1)} ms`;
    const rate = (count, duration) => duration > 0
        ? `${(count * 1000 / duration).toFixed(2)} tokens/s` : "below timer resolution";

    return {
        onPrefillStart(position) {
            reused = position;
            prefillStart = now();
        },
        onPrefillEnd() {
            prefillMs = now() - prefillStart;
        },
        onToken(id) {
            // UTF-8 fragments can be empty, and flushing the decoder can emit text without a token.
            if (id === undefined) return;
            last = now();
            if (first === undefined) first = last;
            else second ??= last;
        },
        reports({ promptTokens, generated }) {
            const fresh = promptTokens - reused;
            return [
                fresh ? `Prefill: ${fresh} new, ${reused} reused, ${ms(prefillMs)} (${rate(fresh, prefillMs)}).`
                    : `Prefill skipped: all ${reused} prompt tokens reused.`,
                first === undefined ? "No output token before EOS." : `Worker time to first token: ${ms(first - started)}.`,
                second === undefined ? "Decode rate requires at least two output tokens."
                    : `Decode: ${rate(generated - 1, last - first)} from first to last token. Second token gap: ${ms(second - first)}.`,
            ];
        },
    };
}
