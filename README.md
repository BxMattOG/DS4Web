# DS4Web

Run **Gemma 4 12B Unified** from local GGUF files in a browser. DS4Web reads model weights in tiles, runs WebGPU compute shaders in a worker and streams the reply into a chat page. The included Node server hosts the app and reports available system memory.

**Gemma 4 12B Unified is the only supported model today.** The DeepSeek, GLM, Mistral and Qwen implementations are experimental, with synthetic tests only. Browser coverage depends on the WebGPU adapter, driver, worker support and available memory. There is no CPU inference fallback.

[Benchmark mode](docs/BENCHMARK.md) · [Performance review](docs/PERFORMANCE.md) · [Local text API](docs/API.md) · [Contributing and adding models](CONTRIBUTING.md)

<details>
<summary>Preview the Classic and ChatGPT styles</summary>

![Classic, the default DS4Web layout with pixel art and top navigation](docs/chat.png)

![ChatGPT style with a collapsible sidebar and a centered local model picker and composer](docs/chatgpt.png)

</details>

## Run locally

Use Node.js 22 or 24 and a browser with WebGPU enabled. No build, package installation or weights are needed for the self-tests.

```sh
git clone https://github.com/BxMattOG/DS4Web.git
cd DS4Web
npm start
```

Open [http://127.0.0.1:8767/](http://127.0.0.1:8767/). Use `npm start -- 9000` to change the port. Opening `index.html` as a file bypasses the server and can prevent worker and shader loading.

1. Open **Diagnostics → Synthetic self-tests** and select **Run Gemma 4 self-test**. It compares a small generated model against reference calculations. The final checkpoint test also uses origin-private storage.
2. Drop the language GGUF into the empty chat or use **Choose model**. For a sharded model, select all GGUF shards from the same export together. Keep optional projector and assistant files separate.
3. Start with a short text prompt and the defaults of 128 new tokens and temperature 0. Press **Enter** to send or **Shift+Enter** for a newline.
4. Open **Diagnostics** after generation for prefill rate, worker time to first token, decode rate, weight sources and the selected decode path. Try a follow-up to see how much of the prompt was reused.
5. Open **Benchmark** in the top bar or sidebar, or use **Diagnostics → Benchmark Gemma 4** to [compare one optimization at a time](docs/BENCHMARK.md). Replay prompts or exact token IDs, check the medians and greedy output, and export JSON. For short prompts with resident weights, try [Decode attention threshold](docs/BENCHMARK.md#testing-decode-attention-thresholds) to compare latency at matching positions. With a partial GPU cache, try [Stream queue depth](docs/BENCHMARK.md#testing-stream-queue-depth) to measure upload waits and throughput. Choose **12B projection test** to run [full-size layers with generated weights](docs/BENCHMARK.md#full-size-projection-tests) without a GGUF. For a separate diagnostic run, enable [GPU and host profiling](docs/BENCHMARK.md#gpu-and-host-profiling).

### Appearance

**Classic** is the default. Select the sun or moon in the top bar and choose **ChatGPT** for a collapsible sidebar and a centered composer. Use **+** to attach media and the arrow to send. To switch back, open **Appearance → Classic** in the sidebar. On phones, tap the menu at the top left to open it.

Both styles support **System**, **Light** and **Dark**. System follows your device. The browser remembers style and color separately when local storage is available. You can switch during a reply without losing the model, draft or conversation. Both styles run locally.

## Experimental reuse of Gemma replies

In **Settings → Model-specific options → Gemma reply KV**, select a mode before starting a new text chat. **Off** preserves standard behavior. **Keep markers and reuse matches** can reduce follow-up work, but it changes the chat template and may change answers. Use **Diagnostics** after a follow-up to see how many generated tokens were reused. See [the controls, synthetic measurements and reproduction steps](docs/REPLY-KV.md).

## Choose compatible weights

Bring your own model files under their applicable terms. DS4Web does not download weights. The [GGUF reader](gguf.js) expects little-endian v3 files. The [Gemma loader](gemma4-weights.js) checks the `gemma4` architecture, exact 48-layer configuration, mixed attention schedule, tensor shapes and tokenizer tables.

| File | Where to select it | What the loader accepts |
| --- | --- | --- |
| Language model | **Choose model** | Gemma 4 12B Unified. Matrix types include Q4_0, Q8_0, F16, BF16 and F32. Norms and other vectors require F32. Gemma matrices using Q4_K are unsupported, including those in typical Q4_K_M files. |
| Media projector | **Attach → Separate vision GGUF** | Matching Unified mmproj with `gemma4uv` for images/video or `gemma4ua` for audio. Select a projector covering every requested modality. |
| Draft model | **Settings → Model-specific options** | Optional `gemma4-assistant` GGUF with the matching vocabulary. Compare its throughput to ordinary generation before enabling it routinely. |

Inspect a file or a set of shards without running inference. Replace the example paths with your own.

```sh
npm run inspect
npm run inspect -- /path/to/model.gguf
npm run inspect -- /path/to/shard-1.gguf /path/to/shard-2.gguf
```

With no files the inspector estimates uniform weight formats. With files it validates the model directory and counts the actual projection formats, including a tied or separate output head. It estimates how many consecutive layers fit at 256 MiB, 1 GiB and 2 GiB by weight size alone. It does not read or verify every weight value. The projection footprint excludes runtime buffers and may differ from the GGUF file size.

## Memory and privacy

- **Settings → Weight memory** controls the GPU and RAM weight caches in GiB. Blank selects automatic budgeting. Zero disables that cache. Missing tiles can be read from the local file. The app allocates tiles as needed up to the limit.
- **[Packed Q4_0 and Q8_0 projections](docs/PERFORMANCE.md#4-packed-feed-forward-projections)** share weights across groups of eight prompt tokens on the portable path, including uneven batches above 32 rows. During prefill and decode, the packed up projection reuses the gate buffer, saving 60 KiB of scratch per token at the 12B width.
- **[Two-row FFN prefill](docs/BENCHMARK.md#testing-two-row-ffn-prefill)** tests sharing input reads across two Q4_0 output rows. The benchmark repeats the default to measure timing variation. It works with a selected GGUF or generated weights.
- **[Fixed Q4 FFN decode](docs/BENCHMARK.md#testing-fixed-q4-ffn-decode)** compares a specialized down projection with the default on fully or partially resident models. It reads the original Q4_0 weights and requires no second copy. This experiment runs only in Benchmark.
- **[Paired FFN scales](docs/BENCHMARK.md#testing-paired-ffn-scales)** is a dedicated benchmark for fully resident Q4_0 decode. It keeps both weight layouts in the chosen GPU cache. Allow an extra 1.48 GiB for Gemma 4 12B. Chat and **All experiments** keep the original layout.
- **[Weight streaming](docs/PERFORMANCE.md#2-stream-uncached-weights)** reads ahead while Gemma processes weights that do not fit in the GPU cache. Multi-tile projections can use two temporary GPU buffers of up to 16 MiB each, separate from the weight cache. Diagnostics reports the amount streamed and time spent waiting for a free buffer.
- **[Text prefill](docs/PERFORMANCE.md#6-wider-text-batches)** defaults to at most 96 rows per pass on eligible devices, with a 32-row fallback for tighter memory budgets. It [reads each distinct text embedding once per batch](docs/PERFORMANCE.md#5-batch-embedding-reads), with up to four file reads in flight. It shares [rotary position tables](docs/PERFORMANCE.md#3-share-rotary-position-tables) across layers in each batch and reuses eligible layers’ key/value (KV) history on the GPU between prompt batches. When decoding starts, it can [reuse the same GPU buffers](docs/PERFORMANCE.md#gpu-kv-handoff) even for a single fused batch. Diagnostics reports the bytes reused and uploaded separately for prefill and decode startup.
- **[Four-query prefill](docs/PERFORMANCE.md#experimental-four-query-prefill)** shares key and value reads across four prompt tokens. Compare it in **Benchmark → Four-query prefill** before enabling **Settings → Model-specific options → Four-query Gemma prefill**. It is off by default. The first run may take longer.
- **[Wide prefill](docs/PERFORMANCE.md#experimental-wide-prefill)** is off by default. Try **Benchmark → Wide prefill** with a partial GPU weight cache and more than 96 fresh tokens. **Settings → Model-specific options → Widen Gemma prefill** allows up to 192 rows when doing so saves a pass. Larger batches use more memory and can change rounding.
- **Partial GPU decoding is automatic** for text without an assistant. DS4Web keeps the first consecutive layers with all their Q4_0 or Q8_0 tiles cached on the GPU, along with their KV history. The rest run through the paged WebGPU path. If only the output head is missing, all layers can still run together. Diagnostics reports the layer and step counts.
- **[Paged decode](docs/PERFORMANCE.md#reusing-paged-projection-buffers)** reuses packed projection buffers during a reply, including for layers outside a resident prefix. It can retain up to 8 MiB of idle buffers plus the two streaming buffers until the reply ends. These allocations are separate from the weight budget.
- **[Paged layer fusion](docs/PERFORMANCE.md#experimental-paged-layer-fusion)** is experimental and off by default. In **Benchmark**, choose **Paged layer fusion** to compare speed and accuracy first. Enable it for text chat without an assistant in **Settings → Model-specific options → Fuse paged Gemma layers**. It saves one readback per eligible layer. Timing gains varied, and GPU rounding can change replies. KV prefixes are reused only within the same mode.
- With the local memory probe, automatic GPU weight caching tops out at **2 GiB**. That can hold up to 16 of 48 uniform Q4_0 layers. Fully resident decoding needs about **6.24 GiB** of Q4_0 projections, plus KV and scratch space. The probe measures system RAM and cannot report free GPU memory. Only raise limits when the device has headroom.
- Prompt tokens and the maximum reply length consume a separate host KV budget. The engine retains up to 1 GiB of GPU KV as it moves from prefill into decoding. Weights and scratch buffers use additional memory. If weights are evicted or GPU KV fills during decoding, generation continues on the paged path. The model's declared 262,144-token context exceeds the current browser memory budgets. Shorten the conversation or lower **Max new tokens** if the KV check fails.
- **[First load](docs/PERFORMANCE.md#compiling-webgpu-pipelines-on-demand)** starts the Gemma output pipeline while preparing the model. Packed Gemma skips three unrelated WebGPU pipelines.
- **[Warm replies](docs/PERFORMANCE.md#reusing-gpu-setup-across-replies)** reuse compiled Gemma pipelines on the same GPU device. With GPU weight caching enabled, DS4Web can also retain up to **4 MiB** of immutable parameters outside the weight budget. Diagnostics reports cache hits, uploads avoided and bytes retained.
- **New chat** clears the transcript and in-memory prefix while retaining warm text weights. Reloading releases the session. Changing weights releases the warm worker, so start a new chat too if you want to discard earlier messages.
- **[FP16 for Gemma KV](docs/PERFORMANCE.md#kv-precision-and-disk-checkpoints)** in **Settings → Model-specific options** halves the space used by KV on the host, GPU and disk. FP32 remains the default. FP16 rounds keys and values and may change generated text. Switching precision starts a fresh worker and prevents reuse of a checkpoint from the other mode.
- **Save and reuse a text prompt KV checkpoint** is off by default. The first potential restore or write verifies the entire selected model. The browser can persist prompt token IDs, hidden state and KV in this origin’s private storage. Treat the checkpoint as sensitive. It survives reload and **New chat**. Use **Diagnostics → Delete Gemma disk checkpoint** to remove it.
- Ordinary chat reads the selected files locally. The [optional API](docs/API.md) sends text prompts and responses through a loopback server and requires a connected browser tab.

## Media

Use **Attach** to select the matching projector and media. Attachments apply to one turn. Reattach them if a later question needs the same input. Audio is limited to 30 seconds and 32 MiB. Video is limited to 128 MiB and sampled at up to 32 frames without sound. Decoding depends on browser codec support. Media turns do not use the warm text session or resident decode.

## Troubleshooting

| Symptom | First check |
| --- | --- |
| WebGPU unavailable or no adapter | Use the loopback URL or HTTPS. Check browser hardware acceleration, GPU drivers and WebGPU support in workers. Run the synthetic tests before loading weights. |
| Unexpected GGUF metadata, tensor type or shape | Run the inspector. Check the exact model variant, quantization and shard set. A projector or assistant cannot replace the language model. |
| Slow first reply | Compare a fresh load with a second run using **New chat**. Check file traffic, shader setup and optional disk verification. See the [measurement guide](docs/PERFORMANCE.md#measure-on-your-device). |
| GPU cache released or device lost | Reduce the GPU cache, close other GPU-heavy tabs and retry with a shorter context. Keep room for KV and scratch buffers. |
| Disk checkpoint skipped | Check browser storage permissions and the 256 MiB checkpoint limit. The limit fits 390 FP32 or 780 FP16 tokens. Enable **Save the longest prefix that fits** to reuse the beginning of a longer prompt. |

## Development

Run `npm test` for the model-free Node suite. The browser diagnostics separately exercise WGSL and GPU readback. See [CONTRIBUTING.md](CONTRIBUTING.md) for the code map, test strategy and model integration checklist.

This repository has no project-wide license declaration. See [third-party notices](THIRD_PARTY_NOTICES.md) for the ggml lookup table.
