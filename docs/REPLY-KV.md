# Experimental Gemma reply KV reuse

**Keep this off for standard chat.** Preserving the empty thought marker changes the model input. A faster response can contain different text. The experiment is for Gemma text chat without a draft assistant. Other models, media turns, API requests and the fixed-prompt Benchmark screen retain their existing behavior.

## Try it locally

1. Open **Settings → Model-specific options → Gemma reply KV**. Leave **Thinking mode**, disk checkpoints and FP16 off. Use temperature zero. Choose the mode before the first turn.
2. Start a new chat. Ask for a detailed answer, then send a short follow-up. Check **Diagnostics** for the prefill count, worker time to first token and how many generated tokens contributed to the reused prefix.
3. Repeat with the same model, prompt, output limit and memory budgets. Compare the last two modes below to isolate the cache benefit. Compare the first and third rows to see whether the template alone changed the answer. Switching this setting clears the in-memory prefix while retaining warm weights and the transcript. Use **New chat** for independent runs.

| Mode | Historical assistant format | Reuse evaluated reply IDs |
| --- | --- | --- |
| Off (standard chat) | Standard | No |
| Reuse exact matches only | Standard | Yes |
| Keep markers without reuse (control) | Empty thought marker | No |
| Keep markers and reuse matches | Empty thought marker | Yes |

## How it works

With thinking off, Gemma starts a new answer after an empty thought channel. The standard [chat template](../gemma4-tokenizer.js) omits this channel when serializing past answers. The first changed ID stops reuse before the reply. Both marker modes insert that same empty sequence once per historical assistant turn. They still strip completed thought text. The extra markers consume context space. With thinking on, both modes use the standard format, so removing a generated thought channel can still eliminate the match.

The [engine](../gemma4-engine.js) records only IDs for which the decoder committed KV rows. At a length stop this usually excludes the last emitted token. The next prompt must match the old prompt in full before any reply IDs can match. Trimming, new token boundaries and edits stop extension at the first differing ID. Every layer must be able to rewind there. If a sliding page has been evicted the engine tries the protected prompt prefix instead. No extra KV pages are reserved. Only the original prompt has a saved scoring row, so a prompt ending inside the old answer needs one final row recomputed.

The reply IDs are in-memory only. Disk checkpoints continue to represent prompt prefixes, which may themselves contain the experimental markers. The checkpoint reader requires matching prompt IDs. Standard Benchmark runs use a fixed assistant reply that may differ from actual model output. Use the dedicated trace below for this experiment.

## Synthetic WebGPU test

Run the app locally and paste this into DevTools. The [trace](../gemma4-reply-trace.js) uses generated weights and two actual generation calls for every trial. No model selection is required.

```js
const { traceGemmaReply } = await import("./gemma4-reply-trace.js");
for (const gpuLimit of [4 * 1024 ** 2, 6144, 0]) {
    const { trials } = await traceGemmaReply({ gpuLimit, runs: 4 });
    console.table(trials.filter(t => t.round > 0));
}
```

The two-layer synthetic model uses a 32-wide embedding, Q4_0 projections, a tied Q8_0 head and FP32 KV. Its random byte output would often be impossible to re-encode. Both turns restrict generation to letters and an exclamation point to exercise an exact match. Each trial starts a fresh conversation, generates a 64-token answer and then generates four follow-up tokens. Tokenization is included. Each mode gets one warm-up, followed by four measured runs with rotating and reversed order. Follow-up time to first token is measured from generation entry to the first token callback. Reported speed is specific to the fixture and the software adapter.

### Follow-up time to first token

Chromium 156.0.8078.79 on Linux, SwiftShader software WebGPU, 4 MiB RAM weight cache. Values are median milliseconds with the measured range in parentheses. Both marker columns use the **same prompt**, so the last column isolates the effect of reusing the reply.

| GPU weight cache | Off | Exact only | Markers, recompute | Markers, reuse | Time saved vs recompute |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full, 4 MiB | 1,058 (988–1,112) | 1,044 (945–1,194) | 1,107 (1,082–1,120) | 517 (479–534) | 53.3% |
| Partial, 6 KiB | 968 (882–989) | 889 (807–966) | 955 (832–1,098) | 492 (466–511) | 48.5% |
| Paged, 0 | 823 (773–857) | 770 (665–928) | 912 (883–1,110) | 477 (450–513) | 47.8% |

Exact-only mode reused zero generated IDs in this non-thinking chat, with 101 fresh rows in both standard modes. Keeping the markers and reusing the reply reduced fresh rows from 101 to 38. The last of 64 emitted tokens was unevaluated. No measured trial read projection weights from disk.

All 12 measured marker-reuse follow-ups matched the four greedy IDs from the marker control. The maximum absolute logit difference for the first distribution was 7.46 × 10⁻⁸ or less. The restricted output vocabulary in this test can hide prediction changes between templates. Do not extrapolate these timings to real 12B throughput or numerical quality.

### Accuracy against the standard template

A separate scalar test compared the experiment with [main at ffc4e9f](https://github.com/BxMattOG/DS4Web/commit/ffc4e9f0b8e71e9ab4dbcb760b2ec4e4710977bd) using unrestricted vocabulary scores before teacher forcing. Two- and 48-layer reduced fixtures covered short replies, a 160-token reply crossing a page boundary, trimming, byte fallback, token merging and removal of completed thought channels.

- Exact-only reuse matched the baseline logits at all 208 positions across 13 cases.
- With markers enabled, reuse and recomputation matched at all 48 positions across three applicable cases.
- **Both marker modes changed the top prediction at 6 of those 48 positions compared with standard chat.** The maximum absolute logit difference was 0.11007. This isolates the change to the template. The test measures numerical behavior on synthetic weights, not answer quality.
