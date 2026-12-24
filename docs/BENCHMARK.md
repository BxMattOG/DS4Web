# Benchmark Gemma 4

Use **Diagnostics → Benchmark Gemma 4** to compare the current defaults with one change at a time. This measures the same browser build, model, prompts and weight cache throughout a run. Keep the Git commit and driver version alongside each exported file if comparing builds.

## Run a comparison

1. Run `npm start`, open the [local app](http://127.0.0.1:8767/) and select the language GGUF or all its shards. Choose **Selected GGUF** in the benchmark. The synthetic choices exercise a small two-layer model with partial, full or zero weight residency.
2. Select a GPU preference. Check the reported adapter before interpreting results. A browser can ignore the preference, omit hardware information or provide a software adapter.
3. Set the GPU and RAM weight budgets in GiB. Blank uses automatic sizing, zero disables that cache. The dialog initially copies the chat budgets. Actual limits can be lower because the app reserves memory for KV and the system.
4. Choose **Prompts and exact token replay**. For a repeatable text conversation, provide a fixed assistant reply between the two user messages. Leave the follow-up blank for an opening turn only. For exact replay, supply a JSON array of integer IDs for each **complete** prompt, including chat markers. The follow-up array must include its prefix. No additional tokens are inserted in this mode.
5. Keep FP32 KV for comparisons across optimizations. Use at least three measured runs and enough output tokens to measure steady decode. Keep the tab visible and other GPU activity low. **Run benchmark** releases any warm chat worker and keeps the conversation. The next chat reloads its weights.
6. Review the medians and warnings, then **Export JSON** before starting another run or reloading. **Stop** cancels after the current operation. Completed turns remain exportable, including cold and warm-up trials. Closing the dialog leaves the operation running.

Start with a single comparison. With three repetitions and two turns, the streaming sweep takes 34 generations. Running every experiment can take much longer on a partially cached 12B model.

## Choosing an experiment

| Question | Suggested comparison | Evidence in the report |
| --- | --- | --- |
| Why does a discrete GPU slow down at 2 GiB with 8 GiB of RAM cache? | **Weight streaming** compares two staging buffers of up to 16 MiB each by default with 8 MiB, 4 MiB and streaming off. | Compare queue submissions, streamed bytes, window counts and slot waits. Verify that measured weight-cache file reads are zero. |
| Does the resident prefix help at the same budget? | **Partial GPU decode** disables the resident prefix. Fully resident decode stays enabled. | Check resident layers, readbacks per decode step, second-token gap and steady throughput. |
| Why does prefill slow down on a fully cached integrated GPU? | **Prefill batch size** compares 32, 48, 64 and 96 rows within device limits. Try at least 96 fresh tokens and a longer prompt. | Check actual batches, prefill uploads, submissions and throughput. Short suffixes can produce identical batches. |
| Which projection path wins? | **Packed projections** compares the automatic path with portable four- and eight-row kernels. | Check prefill projection counts. Both portable variants bypass subgroup tiling. Batches below eight rows keep the short kernel and single-token decode stays unchanged. |
| Does GPU KV reuse help? | **GPU KV reuse** disables retained prefill KV and its handoff to decode together. | Check KV reuse and upload bytes, prefill time and the second-token gap. In-memory prompt prefix reuse remains enabled. |
| Does the combined FFN projection help Intel Xe-LPG? | **Intel Xe-LPG FFN** disables the combined gate and up kernel on eligible devices. | Look for `intelGateUp` in the default prefill counters. Only eligible Q4_0 layers use this kernel. |

**Default only** measures the automatic path. **All experiments** shares one default across comparisons and lists unsupported settings. The default supplies the 16 MiB stream and the maximum supported row count. A change to a limit can leave actual work unchanged. Inspect fallback warnings and effective counters before attributing a speedup.

## Reading the results

The worker loads the model and prepares fixed prompts once. It runs one cold default pass, warms each setting once, then alternates forward and reverse order, rotating the starting point after each pair of rounds. Weights and compiled pipelines stay warm. Each opening starts with an empty prompt cache. Only its follow-up can reuse that opening's prefix. Greedy generation excludes media, speculative assistants and disk checkpoints.

- **Prefill tok/s** divides fresh prompt tokens by prefill time. Time to first token starts at generation entry with IDs prepared. It includes prefix handling, prefill and first-token scoring. Model loading, tokenization and rendering are excluded.
- **Gap** is the interval from the first emitted token to the second. **Steady tok/s** divides the remaining token count by elapsed time from the second token to the last. The JSON also includes throughput from the first token onward. Very short generations can leave metrics unavailable. Paired GPU steps can emit adjacent tokens together.
- Each measured setting reports a median, range and sample count per metric. Percentages compare medians with the default on the same turn. Positive throughput changes and negative latency changes are improvements. Rerun close results and inspect the range. A shared cache that shrinks under memory pressure can affect later settings.
- **Greedy IDs** compares the emitted sequence with the default warm-up for that turn. **Max logit Δ** covers the first output distribution after suppression. The report also checks the final prefill hidden row and records the first differing token index, starting at zero. These checks cover one precision per run and cannot establish corpus perplexity or quality.

## JSON and privacy

The `ds4web-gemma-benchmark/1` download contains settings, adapter and browser information, model size and layout, prompt counts and hashes, individual trials and the measured summary. Each hash is SHA-256 over the prompt's unsigned 32-bit little-endian IDs. Hashes can identify known prompts. Review the file before sharing. The report excludes prompt text, raw token IDs, generated text, filenames and weights.

Each trial records `fresh`, `reused`, attempted `batches`, token arrival times in milliseconds, effective cache sizes and the actual decode path. Counters are grouped by `prefill`, `head` (first-token scoring) and `decode` (including setup). The worker observes WebGPU calls without adding a fence or a readback.

- `submissions` counts queue submissions. `readbacks` counts read mappings. `uploadBytes` sums queue writes and the allocated size of buffers mapped at creation. These are API-level estimates of traffic. Physical bus traffic and GPU execution time require a hardware profiler.
- `gpuHits`, `ramHits` and `fileBytes` count bytes handled by the projection weight cache. Separate embedding reads and operating system file caching are outside these counters.
- `streamBytes` is a subset of uploads. `streamWaitMs` measures wall time waiting to reuse a staging buffer. It can overlap other work. Projection counters count encoded tiles, including retries. Resident decode steps and KV transfers appear under `result`.

## Reproducing the synthetic check

On Chromium 156 with SwiftShader, the **Synthetic · partial** fixture ran **All experiments** with FP32 KV, four output tokens and three measured repetitions. For exact replay, generate the two JSON arrays in a JavaScript console and paste each result into its own field.

```js
JSON.stringify([2, ...Array(71).fill(75), 76])
JSON.stringify([2, ...Array(71).fill(75), ...Array(156).fill(77)])
```

The check completed 90 turns including 66 measured turns. Every measured follow-up reused 72 of 228 tokens. Greedy IDs matched throughout. The largest first-token score difference was 1.04 × 10⁻⁷ with 48-row batches. For the 156 fresh tokens, the default made 20 prefill submissions versus 36 with streaming off. It needed 10 prefill readbacks versus 25 at 32 rows. Partial decode used 18 readbacks across three steps versus 27 when disabled.

The small matrices fit every nonzero stream window in this check. Software adapter timings cannot predict the best window size or kernel for a physical GPU. The Intel-specific comparison is skipped on SwiftShader.
