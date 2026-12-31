# Contributing to DS4Web

Start with the [local setup](README.md#run-locally). The app uses browser ES modules, WebGPU and WGSL. The server and Node tests have no external dependencies.

## Check a change

```sh
npm test
node --test gemma4.test.mjs gemma4-embedding.test.mjs gemma4-ffn.test.mjs gemma4-kv.test.mjs gemma4-prefill.test.mjs gemma4-resident.test.mjs gemma4-rope.test.mjs gemma4-setup.test.mjs gemma4-stream.test.mjs gemma4-timings.test.mjs weight-cache.test.mjs
npm run inspect
npm start
```

- **Node** covers GGUF parsing, tokenizer behavior, sampling, cache accounting, KV history, the API protocol and reduced model logic. It does not execute WGSL.
- **Browser** runs under **Diagnostics → Synthetic self-tests**. Start with **Run self-test** for Q8_0 and **Run Gemma 4 self-test** for the supported model. Run family-specific tests for changes to shared code. Record the browser, adapter and whether it is a software fallback.
- **Interface** changes should be checked in Classic and ChatGPT styles at desktop and phone widths in light and dark mode. Switch styles with a draft open, then reload to check the saved appearance. Try picking and dropping GGUF files, a long filename, keyboard navigation, clearing a draft with **New chat** and opening **Benchmark** from both entry points. Run a synthetic benchmark and check that only wide result tables scroll horizontally.
- **Real weights** are necessary to establish model compatibility and throughput. Keep them outside version control. Follow the [measurement guide](docs/PERFORMANCE.md#measure-on-your-device) for performance changes.

Benchmark every performance change against its base commit. Record the browser, adapter, quantization, shapes, batch sizes and cache state. Report cold and warm runs separately, include medians, ranges and any regressions, and verify outputs. Distinguish kernel timings from generation throughput. For embedding reads use the [embedding benchmark](docs/PERFORMANCE.md#5-batch-embedding-reads). For packed projections use the [feed-forward benchmark](docs/PERFORMANCE.md#4-packed-feed-forward-projections).

The checked-in [Flash reference data](flash-reference.json) is sufficient for normal tests. Regenerating it with `node flash-reference.mjs --write` requires a matching native `../ds4.c` outside this checkout and a C99 compiler. Review changes to the reference against the native source.

## Code map

| Area | Entry points |
| --- | --- |
| Page, selection and session lifetime | [index.html](index.html), [chat.css](chat.css), [chatgpt.css](chatgpt.css), [chat-ui.js](chat-ui.js), [probe-worker.js](probe-worker.js) |
| GGUF directory and range reads | [gguf.js](gguf.js), [flash-weights.js](flash-weights.js), [weight-layout.js](weight-layout.js) |
| Memory budgets and tile residency | [weight-cache.js](weight-cache.js), [gemma4-stream.js](gemma4-stream.js), [gpu-dispatch.js](gpu-dispatch.js) |
| Gemma binding and prompt formatting | [gemma4-weights.js](gemma4-weights.js), [gemma4-tokenizer.js](gemma4-tokenizer.js) |
| Prefill, generation and prompt reuse | [gemma4-engine.js](gemma4-engine.js), [gemma4-layer.js](gemma4-layer.js), [gemma4-prefill.js](gemma4-prefill.js), [gemma4-kv.js](gemma4-kv.js) |
| KV storage and disk checkpoints | [gemma4-kv-format.js](gemma4-kv-format.js), [gemma4-kv.js](gemma4-kv.js), [gemma4-kv-trace.js](gemma4-kv-trace.js), [measurements](docs/PERFORMANCE.md#kv-precision-and-disk-checkpoints) |
| Rotary position tables | [gemma4-rope.js](gemma4-rope.js), [prefill trace](docs/PERFORMANCE.md#3-share-rotary-position-tables) |
| Shared Gemma pipelines and immutable parameters | [gemma4-setup.js](gemma4-setup.js), [setup measurements](docs/PERFORMANCE.md#reusing-gpu-setup-across-replies) |
| Projection scheduling and GPU kernels | [flash-kernels.js](flash-kernels.js), [gemma4-packed.wgsl](gemma4-packed.wgsl), [gemma4-subgroup.wgsl](gemma4-subgroup.wgsl) |
| Attention and resident decode | [gemma4-attention.js](gemma4-attention.js), [gemma4-attention.wgsl](gemma4-attention.wgsl), [gemma4-resident.js](gemma4-resident.js), [gemma4-resident.wgsl](gemma4-resident.wgsl) |
| Media ingestion and projection | [gemma4-media-input.js](gemma4-media-input.js), [gemma4-media.js](gemma4-media.js) |
| Model-free checks | [gemma4-fixture.js](gemma4-fixture.js), [gemma4-probe.js](gemma4-probe.js), [gemma4-trace.js](gemma4-trace.js), [gemma4-ffn-trace.js](gemma4-ffn-trace.js), [gemma4-stream-trace.js](gemma4-stream-trace.js), [gemma4-setup-trace.js](gemma4-setup-trace.js) |

The loopback server serves root-level HTML, CSS, JS, WGSL and JSON assets with lowercase alphanumeric or hyphenated names. It serves only the PNG artwork listed in [serve.mjs](serve.mjs). Keep browser modules in that layout unless the server and asset tests change together. Node-only utilities can live under `scripts/`.

## Adding a model family

1. Document the exact checkpoint revision, GGUF architecture, shapes, allowed quantizations, tokenizer and optional sidecars. Keep experimental support clearly marked.
2. Define metadata and layout validators next to the family code. Register detection, layouts and binding in `loadModel`. Reject incompatible files before dispatch. Preserve bounded reads and validate missing, duplicate and truncated shards.
3. Implement the tokenizer, template, stop IDs and special cases. Test exact IDs against a known reference, including Unicode, byte fallback, multi-turn prompts and any media delimiters.
4. Implement a small scalar reference and a deterministic fixture. Compare layer activations, KV or recurrent state, logits and generated IDs. Cover context limits, cache eviction and aborts. For speculative generation include rejected drafts and seeded sampling.
5. Wire generation and diagnostics into the worker and UI. Feature-detect optional shaders, preserve a portable WebGPU path and define when state can be reused or must be released. Keep the Gemma API model restriction explicit.
6. Before declaring support, record results with real weights and reference outputs on named browser/device combinations. Include cold and warm runs, memory limits and known unsupported features.

As families grow, move architecture detection, binding, tokenizer construction, media handling and generation behind one registration per family. The current branching in `loadModel`, `runGeneration` and `generateFlash` makes it easy to add a model to only part of the application.

## Reporting problems

Include the commit, OS, browser version, adapter, model variant and quantization, cache settings, prompt length, output length and the smallest public reproduction. For slowdowns, include the before/after Diagnostics summaries and distinguish first load, warm weights and prefix reuse. Remove bearer tokens, private text, local paths and identifying filenames. Do not attach weights, personal media or prompt checkpoints.
