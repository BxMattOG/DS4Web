# Gemma 4 12B performance review

Use [Benchmark Gemma 4](BENCHMARK.md) in Diagnostics to investigate hardware differences. For a partially cached model, start with weight streaming, [wide prefill](#experimental-wide-prefill) and partial decode. For a fully cached model, start with prefill batch size and the packed projection path. Repeat interesting cases with [GPU timestamps](BENCHMARK.md#gpu-and-host-profiling) to break down the cost by operation. [Full-size projection tests](BENCHMARK.md#full-size-projection-tests) can isolate streaming and kernel behavior without the full GGUF.

The review of [5957ee0](https://github.com/BxMattOG/DS4Web/tree/5957ee051190beaf80affe7edfb8e92c390aac03) identified a gap between the automatic GPU weight cache ceiling of 2 GiB and the 6.24 GiB needed for full Q4_0 residency. **Partial GPU decoding now runs automatically** when at least the first layer fits. At 2 GiB, up to 16 of 48 uniform Q4_0 layers can keep their intermediate results and KV on the GPU across decode steps. The remaining layers and output head still account for most of the weight traffic. [Packed projections](#4-packed-feed-forward-projections) now share weights across eight prompt tokens and fuse the feed-forward activation on the portable path. [Fused text prefill](#1-reuse-kv-across-text-batches) keeps eligible layers’ KV on the GPU between prompt batches and [passes it directly into decoding](#gpu-kv-handoff).

| Order | Experiment | Primary metric | Main risk |
| --- | --- | --- | --- |
| 1 | Benchmark partial decoding on real hardware against the same weight budget before this change | Decode tokens/s, mappings and KV uploads per step at the default budget | Stale state after eviction, cancellation or rewind |
| 2 | Benchmark KV reuse through the first decode step | Prefill tokens/s, second-token gap and upload bytes at 1K and 4K context | Memory pressure and ring wrap |
| 3 | Measure [weight streaming](#2-stream-uncached-weights) on a discrete GPU and an integrated GPU | File bytes, queue waits and latency on a partially cached model | Overshooting the memory budget |
| 4 | Measure [warm setup reuse](#reusing-gpu-setup-across-replies) on hardware and tune the packed matrix and attention kernels | Time to first token, second-token gap and warm throughput | Adapter-specific regressions |
| 5 | Reduce resident KV readback and sampling overhead | Resident decode tokens/s, tail latency and output parity | Losing exact fallback and sampling semantics |

These priorities reflect the current execution paths and byte counts. The relative time spent on disk I/O, JavaScript, GPU memory traffic and compute still needs measurement on the target device.

## What was measured

The Node suite and the browser's synthetic diagnostics ran without downloaded model weights. Chromium 156 on Linux reported **SwiftShader**, a software WebGPU adapter. The Gemma self-test measured maximum absolute errors of 3.70e-6 for resident prefill versus the host path, 3.64e-6 for chained prefill and 1.12e-7 for fully resident decode and eviction fallback versus scalar logits. With just the first layer resident, the largest difference from scalar output scores and new KV rows was 9.54e-7. Sampled tokens matched after prompt reuse and forced weight eviction. The fixed 32-lane subgroup kernel, physical GPU throughput, other browser engines and a real 12B checkpoint remain unverified.

### WebGPU operation counts

[The trace](../gemma4-trace.js) uses the existing **two-layer** Gemma fixture, portable kernels, a 4 MiB RAM cache, 73 prompt tokens in 32-row batches and eight greedy output tokens. See [wider text batches](#6-wider-text-batches) for the current default. Each run recomputes the prompt. The warm run reuses weights and kernels. At 6 and 12 KiB, a third run disables resident decoding while keeping the same warm cache and prefill kernels. All ten runs returned identical token IDs. Each cell gives queue submissions / readback mappings.

| GPU weight cache | Run | Prefill | First output head | Seven subsequent decode steps |
| --- | --- | ---: | ---: | ---: |
| Disabled | Cold | 45 / 24 | 1 / 1 | 112 / 63 |
| Disabled | Warm | 45 / 24 | 1 / 1 | 112 / 63 |
| 6 KiB, first layer | Cold | 31 / 18 | 1 / 1 | 63 / 42 |
| 6 KiB, first layer | Warm | 24 / 15 | 1 / 1 | 63 / 42 |
| 6 KiB | Warm, paged control | 24 / 15 | 1 / 1 | 112 / 63 |
| 12 KiB, both layers with paged head | Cold | 17 / 10 | 1 / 1 | 14 / 14 |
| 12 KiB, both layers with paged head | Warm | 3 / 3 | 1 / 1 | 14 / 14 |
| 12 KiB | Warm, paged control | 3 / 3 | 1 / 1 | 112 / 63 |
| 4 MiB | Cold | 17 / 10 | 1 / 1 | 7 / 7 |
| 4 MiB | Warm | 3 / 3 | 1 / 1 | 7 / 7 |

With the **same 6 KiB cache**, one resident layer reduced decode readback mappings from 9 to 6 per step. With **12 KiB**, two resident layers and a paged output head reduced them from 9 to 2. Full residency used one mapping per step on this fixture. Prefill counts stayed the same in each control pair. These counts measure synchronization frequency. Throughput on real hardware remains unmeasured.

A second trace uses the **48-layer attention schedule** with tiny matrices, an eight-token sliding window and an 84,672-byte GPU weight cache. It processes 27 prompt tokens and emits three greedy tokens. With the first 16 layers resident, the two subsequent decode steps used 506 submissions and 260 readbacks. With paged decoding and the same cache, they used 754 submissions and 386 readbacks. That is **130 versus 193 mappings per step** with identical output IDs. Only the layer count and local/global pattern match the 12B architecture.

To reproduce, start the app, open its browser developer console on the idle local page and run the following. The trace creates a separate device, counts calls on that device and destroys it afterward. It never uses the selected files.

```js
const { traceGemma } = await import("./gemma4-trace.js")
console.log(await traceGemma())
console.log(await traceGemma({ fullDepth: true }))
```

## Where the memory goes

### Projection weights

Run `npm run inspect` for uniform formats or `npm run inspect -- /path/to/model.gguf` for the actual matrix types. The [layout](../gemma4-weights.js) gives 40 sliding layers with seven projections, eight global layers with six, and one vocabulary projection. Global K and V share a projection. With tied embeddings the head is counted once. An untied input embedding needs only selected rows for this calculation.

| Uniform matrix type | Attention | Feed-forward | Output head | Total per complete projection scan | Resident formats eligible |
| --- | ---: | ---: | ---: | ---: | --- |
| Q4_0 | 1,290.9 MiB | 4,556.3 MiB | 540 MiB | 6.237 GiB | Yes |
| Q8_0 | 2,438.4 MiB | 8,606.3 MiB | 1,020 MiB | 11.782 GiB | Yes |
| F16 or BF16 | 4,590 MiB | 16,200 MiB | 1,920 MiB | 22.178 GiB | No |
| F32 | 9,180 MiB | 32,400 MiB | 3,840 MiB | 44.355 GiB | No |

Q4_0 uses 18 bytes per 32 weights and Q8_0 uses 34. Mixed files can differ materially. The label printed by `bindGemma` comes from one feed-forward tensor. A floating-point head prevents fully resident decode but leaves packed layers eligible for partial decoding.

At a 2 GiB GPU cache ceiling, at least **4.24 GiB** of a uniform Q4_0 scan must come from outside the GPU weight cache on each ordinary single-token decode step. RAM hits avoid file reads but still need GPU staging. These are logical bytes. OS page caching, unified memory, driver copies and shader reuse affect physical traffic. Prefill amortizes each layer scan across a batch and applies the output head only to the last prompt row.

### Key/value history

The default FP32 KV payload per new token is `2 × head width × KV heads × 4 bytes` per layer. The 40 sliding layers together add 640 KiB per token up to a 1,024-row window. The eight global layers add 32 KiB per token throughout. A new row across all layers is **672 KiB**.

| Total tokens | Live KV payload | Host budget estimate for text |
| ---: | ---: | ---: |
| 128 | 84 MiB | 84 MiB |
| 1,024 | 672 MiB | 672 MiB |
| 2,048 | 704 MiB | 864 MiB |
| 4,096 | 768 MiB | 928 MiB |
| 8,192 | 896 MiB | 1,056 MiB |
| 12,288 | 1,024 MiB | 1,184 MiB |
| 262,144 | 8,832 MiB | 8,992 MiB |

[Host history](../gemma4-attention.js) rounds to 128-row pages and allows sliding overlap during a batch. For 32 through 128 rows the sliding allowance rounds to 1,280 rows at long contexts. At 160 or 192 rows it rounds to 1,408, adding up to 80 MiB for FP32 or 40 MiB for FP16. The [engine](../gemma4-engine.js) checks prompt plus maximum generation length. Protected rewind pages can take up to 512 MiB of remaining budget.

- In FP32, the [worker](../probe-worker.js) budgets up to a quarter of reported free RAM for host KV, capped at 4 GiB. Without the probe the engine defaults to 1 GiB. These budgets admit up to 105,472 and 7,168 text tokens respectively under the current formula. Actual available memory can be lower.
- [Resident GPU KV](../gemma4-resident.js) has a separate 1 GiB limit. With 128 MiB storage bindings, 256 MiB buffers and 256-byte alignment the planner returns 12,288 tokens and 512-row global pages for all 48 layers. A shorter resident prefix can support more positions within the same budget. At capacity, generation can continue on the paged path. This limit excludes weight buffers and scratch.

### KV precision and disk checkpoints

**FP32 is the default.** Choose **Settings → Model-specific options → Use FP16 for Gemma KV memory and checkpoints** to trade precision for space. The same setting applies to host pages, GPU attention, new KV readbacks and the optional disk checkpoint. Query vectors, attention sums, logits and the checkpoint’s final hidden row stay in FP32. Weights are unchanged. Rounding can affect logits and token choices. Switching formats starts fresh and prevents cross-precision reuse.

| Gemma 4 12B storage or limit | FP32 | FP16 |
| --- | ---: | ---: |
| New KV per token across 48 layers | 672 KiB | 336 KiB |
| Live KV at 4,096 tokens | 768 MiB | 384 MiB |
| Host KV budget estimate at 4,096 tokens | 928 MiB | 464 MiB |
| Host capacity with 1 GiB, including page overlap | 7,168 tokens | 39,936 tokens |
| All-layer GPU KV capacity with 1 GiB | 12,288 tokens | 45,056 tokens |
| Longest checkpoint within 256 MiB | 390 tokens | 780 tokens |

These are shape and budget calculations. The two capacity limits are independent. GPU estimates use the device limits above and require resident weights. The 40 sliding layers stop growing at their window, leaving more room for the eight global layers when storage shrinks. The [inspector](../scripts/inspect-gemma.mjs) reports both host estimates.

The [host](../gemma4-attention.js) stores compact pages as binary16 words. [Portable WGSL](../gemma4-resident.wgsl) packs adjacent components together and [attention](../gemma4-attention.wgsl) unpacks them for FP32 arithmetic. This works without `shader-f16`. Browsers without `Float16Array` use the scalar conversion routines. The GPU and host share the same packed layout through ring wraps, global pages, prefill handoff, eviction and rewind.

**Disk KV is optional.** One local file stores the precision marker, length, model identity, prompt IDs, hidden row and live layer histories. FP32 remains compatible with existing files. Both formats use `40 + 4 × (tokens + 3840) + live KV bytes`. A successful new save replaces the previous checkpoint. The file can reveal the prompt and survives a reload. Clear it in Diagnostics.

- The [reader](../gemma4-kv.js) checks file shape, precision and the candidate prefix IDs first. A plausible restore or fitting write still requires verification of all selected model files, cached for the same file selection. An oversized prompt can restore a matching shorter prefix even with partial saving off.
- Enable **Save the longest prefix that fits** to checkpoint the first 390 or 780 tokens of a longer text prompt. The [engine](../gemma4-engine.js) takes the hidden row at the cutoff inside its existing batch. It writes the prefix before sliding pages can be evicted. A reused prefix at or beyond the cutoff is left alone. With partial saving disabled, oversized writes are skipped.
- Saving a full prompt runs after prefill and before initial scoring. Saving a partial prefix runs during prefill. Both can add first-token latency. Media turns bypass disk reuse. Interrupted writes abort, and an incompatible or damaged checkpoint falls back to prompt evaluation.

#### Checkpoint measurements

Compared with [340ac02](https://github.com/BxMattOG/DS4Web/tree/340ac02) in Chromium 156 on Linux. The [storage benchmark](../gemma4-kv-trace.js) used origin-private file storage and 128 synthetic tokens at the real widths of all 48 layers. It alternated the order of the three configurations, with one warm-up and six measured calls per format. The model key was already available. Medians and ranges include writing and closing the file or restoring the histories, respectively. All stored KV components and hidden values round-tripped exactly within each precision.

| Format | File bytes | Write median (range), ms | Restore median (range), ms |
| --- | ---: | ---: | ---: |
| Base FP32 | 88,096,296 | 805 (520–1,128) | 896 (612–1,066) |
| Updated FP32 | 88,096,296 | 668 (432–1,091) | 518 (347–779) |
| Updated FP16 | 44,056,104 | 366 (291–478) | 311 (229–370) |

Restoring now checks finite values in a loop and copies already packed KV directly into pages. Write times varied considerably. The small header, IDs and hidden row explain why the file size is slightly above half.

A separate miss test used a 512-token FP32 prompt, an empty directory, no cached identity, a synthetic 256 MiB in-memory model file and partial saving disabled. Across six alternating pairs the median checkpoint check fell from **789.6 ms to 0.5 ms**. Model verification read 256 MiB per attempt before and zero bytes after. This test excludes actual generation and physical SSD latency.

**Reusing a partial checkpoint.** On the two-layer fixture below, a test limit allowed exactly 48 of 73 prompt tokens to fit. With one layer resident, warm weights, verified model identity and an empty in-memory prompt cache, restoring the prefix left 25 tokens to evaluate. Across six alternating pairs per format, median time from generation start to first ID fell from 655.65 to 324.60 ms in FP32 and from 716.55 to 311.15 ms in FP16. All four greedy output IDs matched the no-disk control within each mode. These timings exclude the initial save and model loading.

#### Generation measurements

The two-layer synthetic workload used a 73-token prompt, eight greedy outputs, a fresh prompt cache per reply and no disk checkpoint. The table compares FP16 against the base FP32 implementation. Each row uses six warm pairs in alternating order after one warm-up pair. Decode includes resident setup and the seven steps after the first token.

| GPU weight cache | Prefill median, ms | Decode median, ms | Peak retained prefill KV, bytes |
| --- | ---: | ---: | ---: |
| Disabled | 687.40 → 649.85 | 528.20 → 510.30 | 0 → 0 |
| 6 KiB, one resident layer | 751.20 → 698.70 | 337.75 → 303.95 | 4,992 → 2,496 |
| 4 MiB, fully resident | 1,001.15 → 895.55 | 233.00 → 241.95 | 15,360 → 7,680 |

The most consistent benefit on **SwiftShader** was lower memory use. Median prefill time fell 5.5–10.5% in this run. Decode took 10.0% less time with one resident layer and 3.8% longer with both layers and the head resident. Earlier runs with a temporary shader buffer showed slower prefill. The final shader packs adjacent rotations directly. Software timings varied across sessions and cannot establish a hardware speedup.

All 21 FP16 pairs including warm-ups preserved greedy IDs. Maximum absolute differences were 0.00310 in live KV and 0.00434 in the last prompt hidden row. A separate FP32 comparison matched the original IDs, hidden row and KV bytes in all 21 pairs. The table shows both revisions at default precision, with the same warm-up and six measured pairs per budget.

| GPU weight cache | FP32 prefill median, ms | FP32 decode median, ms |
| --- | ---: | ---: |
| Disabled | 652.90 → 667.05 | 494.60 → 428.20 |
| 6 KiB, one resident layer | 661.55 → 667.75 | 329.95 → 372.35 |
| 4 MiB, fully resident | 803.20 → 779.65 | 207.65 → 209.55 |

**Initial FP32 results with one resident layer.** See the [follow-up investigation](#investigating-fp32-partial-residency) for repeat runs and uncertainty estimates. The first six warm pairs showed 12.9% longer decode time. Another 14 pairs in a fresh session showed 369.30 → 423.90 ms. In a third session we reversed which version initialized and ran first. Across those 20 pairs decode took 350.50 → 347.85 ms. Each session alternated execution order after one warm-up pair.

Across all 40 warm pairs, median prefill rose from 732.95 to 804.45 ms (+9.8%) and decode from 357.30 to 377.05 ms (+5.5%). The median percentage changes within individual pairs were +3.4% and +2.6%, respectively. All FP32 token IDs, hidden rows and KV bytes matched. For comparison, running the base version on both sides for 14 warm pairs with separate weight caches gave a 0.8% difference in prefill medians and 7.7% in decode. Recheck partial residency on the target device before drawing throughput conclusions. Real-model quality and physical GPU throughput remain unverified.

To reproduce the storage comparison, serve two snapshots as in the [feed-forward experiment](#reproduce-the-comparison), using `340ac02` for the baseline. From the idle candidate page run the following. The trace creates and deletes a unique test directory and never opens a chat checkpoint. The handoff trace uses a small model and checks uploaded bytes against a host-copy control.

```js
const { bindGemmaCheckpoint: control } = await import("../baseline/gemma4-kv.js")
const { traceGemmaCheckpoints } = await import("./gemma4-kv-trace.js")
console.table(await traceGemmaCheckpoints({ control }))
const { traceGemma } = await import("./gemma4-trace.js")
console.log(await traceGemma({ half: true, compareHandoff: true }))
```

#### Investigating FP32 partial residency

**The original slowdown did not repeat consistently.** We compared [the original FP32 code](https://github.com/BxMattOG/DS4Web/tree/340ac02) with [the KV changes](https://github.com/BxMattOG/DS4Web/tree/4a286dd) using the same two-layer workload above. Across 148 warm pairs, **prefill took 1.9% longer and decode took 0.2% less time**. Both intervals include zero. A small regression is still possible, so the next check is a run on a physical GPU.

| Chromium 156 on SwiftShader, one resident layer | Warm pairs | Prefill time change (95% interval) | Decode time change (95% interval) |
| --- | ---: | ---: | ---: |
| Initial alternating runs | 40 | +7.6% (+1.6% to +13.8%) | −0.1% (−7.3% to +6.7%) |
| Randomized order | 40 | −3.1% (−7.5% to +1.4%) | +3.6% (−2.0% to +9.8%) |
| Alternating, two logical CPUs | 14 | −0.2% (−6.0% to +5.5%) | −0.3% (−10.5% to +8.3%) |
| Alternating, one logical CPU | 14 | +1.7% (−6.5% to +9.8%) | +4.2% (−8.8% to +18.8%) |
| Randomized, two logical CPUs | 40 | +2.3% (−0.9% to +5.6%) | −5.4% (−12.3% to +1.6%) |
| **All comparisons** | 148 | +1.9% (−0.5% to +4.3%) | −0.2% (−3.7% to +3.4%) |
| Two copies of the baseline, two logical CPUs | 20 | −3.2% (−10.3% to +6.1%) | −1.4% (−14.7% to +11.0%) |

Positive values mean the candidate took longer. The initial 9.8% and 5.5% estimates compared separate medians. Using that same calculation on all 148 pairs gives +0.45% for prefill and +1.90% for decode. To account for changing machine load, the table above uses the geometric mean of the candidate-to-baseline time ratios for consecutive runs on the same device. The baseline-only control and profiling runs are excluded from the 148 pairs. The intervals use 10,000 bootstrap samples of two-pair blocks within each browser session. They describe run-to-run variation on this machine. They do not predict variation across devices.

For the randomized tests, each block ran both orders, starting with a seeded choice. A second browser session reversed which build initialized first. The first pair in each session warmed the caches and was excluded. The initial 40-pair comparison used alternating order.

SwiftShader runs on the CPU. The environment exposed three logical CPUs with a quota equivalent to two. During the randomized sessions the Linux control group reported throttling in 812 of 1,148 scheduling periods. Limiting the benchmark to two CPUs reduced that to 21 of 1,062 periods. The counters cover the whole group, so they cannot assign a delay to either version.

**Where the time went**

- Both builds produced identical IDs, final prompt hidden states and live KV bytes at the same cache state. A cold first batch can run before a full layer is cached. In a separate check, warming the weights changed hidden values by at most 9.54e-7 and KV values by at most 1.19e-6 in both versions. Greedy IDs stayed the same.
- Twelve additional warm pairs with WebGPU timestamps showed identical dispatches, submissions, mappings and bytes per phase. Prefill used 60 dispatches, 24 submissions and 15 mappings. Seven decode steps used 147 dispatches, 63 submissions and 42 mappings. Median total compute-pass time during decode was 186.1 ms on the baseline and 185.6 ms on the candidate. The single-page attention pipeline moved from setup to first use. Neither version compiled a pipeline during a warm reply.
- Isolated WGSL tests used 16 query heads, 80 KV rows and the 12B widths of 256 and 512. All 12 cases returned byte-identical results. Global QKV prefill varied from 11.4% faster in 16 pairs to 10.2% slower in 64 pairs and 2.2% slower in 64 more with reversed order. The last 95% interval, resampling individual shader pairs, spanned −3.0% to +7.5%.
- Copying and validating an already mapped FP32 buffer took 11.10 → 3.95 ms for four sliding layers of 32 prefill rows and 0.97 → 0.24 ms for one decode step over the first 16 layers. These medians cover 20 paired measurements of the host operations alone. The fixture’s corresponding operations were below 0.06 ms per call.

**Reproduce on another adapter.** Serve the [two snapshots](#reproduce-the-comparison) using `340ac02` for the baseline and the current branch for the candidate. Run the [FP32 trace](../gemma4-fp32-trace.js) from the idle candidate page. It uses synthetic weights, checks the partial decode path and compares outputs after timing. Repeat in a fresh browser session with `{ seed: 1099, reverse: true }`. Record the adapter and browser alongside both results.

```js
const { traceGemmaFp32 } = await import("./gemma4-fp32-trace.js")
const { summary, pairs } = await traceGemmaFp32({ seed: 904 })
console.table(summary)
console.table(pairs)
```

## Prefill

[Generation](../gemma4-engine.js) tokenizes the full conversation, finds a reusable prefix, [embeds new tokens](#5-batch-embedding-reads), then processes text in [batches of up to 96 rows](#6-wider-text-batches) on both portable and tiled paths. [Layer execution](../gemma4-layer.js) tries a group of up to four layers, a single complete layer, attention-only fusion, then the host-coordinated path. The fused paths require at least eight rows, compatible packed weights and GPU cache hits. Cold tiles become eligible only after they have been loaded.

### 1. Reuse KV across text batches

During a multi-batch text prompt, [fused prefill](../flash-kernels.js) can now keep prior keys and values on the GPU. Each layer has its own [buffer keyed by host history](../gemma4-prefill.js). Grouped layers, individual layers and attention-only fusion can use the same buffer for a given history.

- **Global attention** appends rows in order. A layer needs the entire visible history in one storage binding. The limit is the smaller of 32 MiB and the device limit, or up to 8,192 rows in FP32 and 16,384 in FP16 for a 12B global layer. Once the next batch would exceed it, that layer releases its buffer and can continue through paged attention.
- **Sliding attention** reserves up to `window − 1 + batch size` rows in a ring. For a 1,024-row window and a 32-row batch, 1,055 slots preserve the oldest row the first query can see while all 32 new rows are written. The [attention shader](../gemma4-attention.wgsl) reads across wraps in chronological order. A wrapped readback uses two copies into the same mapped buffer.
- **Fallback and lifetime** depend on the host copy. Only a successful, validated batch advances the GPU position. First use after a restored prefix or a gap seeds the buffer from host pages. If the weight budget shrinks or a fused allocation fails, the engine releases retained KV and can reload the visible rows from the host. A failed allocation gets a retry without retained scratch. Cancellation frees retained buffers. Successful prefill releases scratch space and can keep KV through first-token scoring.
- **Memory** is capped at 1 GiB of retained GPU KV for the prompt, separate from weights, host history and temporary scratch. The group planner still limits the active KV span to 64 MiB. The engine still reads new KV rows back for recovery. When a reply can use the GPU handoff, prefill reserves room for the first decode step in sliding rings and rounds global storage up to a page boundary or the requested context length, whichever comes first.

#### Measured transfers

The same warm weights and prompt were used twice, once with retention disabled and once enabled. Each reduced-width fixture processed 73 tokens in batches of 32, 32 and 9 on Chromium with SwiftShader. Every pair returned identical greedy token IDs and used the same number of queue submissions and readback mappings.

| Fixture | GPU weight cache | Prior KV uploaded without reuse | Prior KV uploaded with reuse | All prefill `writeBuffer` bytes without → with reuse | Peak retained KV |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 layers, 1 cached | 6 KiB | 1,792 B | 0 B | 59,416 → 57,624 | 4,992 B |
| 2 layers, 2 cached | 12 KiB | 14,080 B | 0 B | 30,624 → 16,544 | 15,360 B |
| 48 layers, 16 cached | 84,672 B | 49,664 B | 0 B | 1,068,096 → 1,018,432 | 89,344 B |

The prior KV columns cover fused layers only. The trace independently counts bytes passed to `queue.writeBuffer` during prefill. The difference equals the reported reuse. Weight staging via mapped buffers, compute time and physical memory traffic are outside that measurement. Cold layers can still need a one-time upload. On the first 48-layer run, fused prefill uploaded 20,736 bytes and reused 28,928 bytes.

To repeat the comparison, start the app and run these calls from the idle page’s developer console. The second call uses the 48-layer schedule with small matrices.

```js
const { traceGemma } = await import("./gemma4-trace.js")
console.log(await traceGemma({ comparePrefill: true }))
console.log(await traceGemma({ comparePrefill: true, fullDepth: true }))
```

The Gemma self-test compares outputs and KV across four uneven batches and two ring wraps. An additional reduced-width check started with 1,019 host rows and a 1,024-row sliding window. For both 32- and 96-row batches, activations and new KV matched the upload-every-batch control exactly. The initial 260,864-byte upload seeded both the local and global layers. Subsequent batches avoided 535,040 and 559,616 bytes respectively.

#### Estimates for Gemma 4 12B

Without retention, an entirely fused batch starting at position `s` would upload `640 × min(s, 1023) + 32 × s` KiB of old KV. For the first 16 layers alone, the corresponding expression is `224 × min(s, 1023) + 8 × s` KiB. Summing over the prompt gives the following **potentially avoidable prior KV uploads** for warm layers with continuous fusion. These are shape calculations. They exclude unselected layers, weights, scratch, new KV readback and initialization of the decoder.

| Prompt | All 48 layers, batch 32 | All 48 layers, batch 96 | First 16 layers, batch 32 | First 16 layers, batch 96 |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 10.17 GiB | 3.38 GiB | 3.51 GiB | 1.17 GiB |
| 2,048 | 31.64 GiB | 10.77 GiB | 10.88 GiB | 3.70 GiB |
| 4,096 | 77.57 GiB | 25.85 GiB | 26.35 GiB | 8.78 GiB |

At 4,096 tokens, retaining the first 16 layers needs about 263 MiB with 32-row batches or 277 MiB with 96-row batches. The 16-layer example assumes 14 sliding and two global layers. Measure the actual eligible layers and time to first token on hardware before estimating any throughput gain.

### 2. Stream uncached weights

The [projection loop](../flash-kernels.js) still uses cached weights first. While the GPU cache has room, new dense tiles can enter it through the existing upload path. For a multi-tile projection, QKV group or feed-forward block, the [stream](../gemma4-stream.js) handles consecutive dense tiles that miss the GPU cache and cannot fit. This applies to both prefill and decode, including a zero GPU cache budget.

1. The [weight cache](../weight-cache.js) finds a run of RAM hits or a contiguous file range. A GPU hit, a tile that fits the remaining cache or a change of source ends the run. RAM entries retain independent tile storage so one tile cannot keep an entire file window alive.
2. Start one future read before submitting the current window. Upload tiles at aligned offsets and bind each exact padded range so the shader sees the correct row count. The window uses one submission and keeps the original dispatch order.
3. Alternate between two temporary GPU buffers. Each stores up to 16 MiB, separate from persistent weights. Mark each submission’s completion and wait only if the next buffer is still busy. The final output mapping completes the projection. Current and future file windows can also occupy up to 32 MiB of host memory together. RAM cache entries, browser upload copies and other scratch space are separate.
4. If the memory monitor lowers a cache limit or becomes unavailable, the stream falls back to individual tiles. After an allocation failure, paged decode first releases any [retained projection buffers](#reusing-paged-projection-buffers) and retries without reuse. A streaming allocation failure with temporary buffers falls back to individual tiles before giving up persistent KV or cached weights. Read errors, cancellation and validation failures still propagate.

#### Queue depth experiment

The [stream queue depth benchmark](BENCHMARK.md#testing-stream-queue-depth) groups submissions in pairs or triples before requesting a completion notification. Chat still uses one notification per intermediate window. The final output mapping covers the last group.

On Chromium 156 with SwiftShader, the following medians cover four warm trials per setting with generated Q4_0 weights and a RAM cache. Each trial streamed the same 99,532,800 bytes through the full 3,840 × 15,360 FFN. The control used `c8cb111`. The order rotated each round and all output elements matched exactly.

| Maximum queued windows | Window size | Submissions | Stream fences | One row, ms | Eight rows, ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 16 MiB | 6 | 5 | 2,575.10 | 7,186.00 |
| 4 | 16 MiB | 6 | 2 | 2,618.00 | 7,041.15 |
| 6 | 16 MiB | 6 | 1 | 2,743.80 | 7,120.40 |
| 4 | 8 MiB | 12 | 5 | 2,699.15 | 7,138.25 |

At four windows of 16 MiB, median one-row stream wait fell from 1,735 to 806 ms, yet total time rose 1.7%. A second one-row run in the benchmark UI measured a 0.6% reduction. The eight-row gain was 2.0% in the initial sweep. The smaller 8 MiB windows halved staging space and doubled submissions. These software-adapter timings give no consistent reason to change the default. Measure both turn latency and throughput on physical GPUs with partially cached weights.

The two-layer **Synthetic · partial** comparison stresses queue overhead with 1 KiB windows. Four measured FP32 runs per depth used eight greedy outputs, a 76-token opening and a 228-token follow-up with 72 reused tokens. All greedy IDs, first-token logits and final prefill hidden rows matched. On the follow-up, steady decode rose from 16.30 tokens/s to 18.56 at depth four and 20.84 at depth six. At depth six, the first-to-second-token gap also grew from 60.50 to 91.35 ms. This fixture overemphasizes synchronization costs compared with full-size projections.

#### Measured feed-forward traffic

These results predate [packed activation fusion](#4-packed-feed-forward-projections), which removes one submission per portable block. The [streaming trace](../gemma4-stream-trace.js) runs one synthetic Q4_0 Gemma 4 12B feed-forward block with the production dimensions (3,840 embedding, 15,360 hidden) and 4 MiB tiles. Each configuration runs eight input rows from a memory-backed File, then one row from RAM. The GPU weight cache is disabled. The control uses the previous per-tile uploads. The three matrices total **99,532,800 bytes per call** in every case. The outputs matched element for element.

| Window per buffer | File reads on the first call | Submissions per call | Temporary weight buffers allocated per call | Total bytes allocated for those buffers |
| --- | ---: | ---: | ---: | ---: |
| Individual tiles | 24 | 25 | 24 | 99,532,800 |
| 4 MiB | 24 | 25 | 2 | 8,388,608 |
| 8 MiB | 12 | 13 | 2 | 16,777,216 |
| 16 MiB (default) | 6 | 7 | 2 | 33,554,432 |

All RAM calls made zero file reads. The submission count includes the activation between the input and output projections. Allocation totals count each buffer once across the call. Peak physical memory depends on the browser and driver.

**Timing was effectively flat on SwiftShader.** The following medians cover three isolated sweeps in ascending, descending and ascending order of window size. The control waits for the entire queue twice. The 16 MiB stream waits four times for an older buffer, allowing work submitted afterward to continue. Elapsed time includes any lazy kernel compilation and the final readback.

| Call | Median wait, control → 16 MiB | Median elapsed, control → 16 MiB |
| --- | ---: | ---: |
| 8 rows, file | 6.93 → 6.68 s | 9.94 → 10.00 s |
| 1 row, RAM | 3.78 → 3.52 s | 5.04 → 5.07 s |

The 16 MiB windows gave the fewest reads and submissions and the lowest median wait among the tested sizes. In the eight-row case, the control ranged from 9.89 to 12.54 seconds and streaming ranged from 9.74 to 10.41 seconds. This software adapter and in-memory file cannot establish a disk or GPU throughput improvement on real hardware.

A separate two-layer generation check used smaller matrices, 512-byte tiles and a 6 KiB GPU weight cache. For a 73-token prompt and five generated tokens, one resident layer and warm weights, queue submissions fell from 258 to 112. With both layers and the head fully cached, the count stayed at eight and streaming stayed idle. All token IDs matched. Forced allocation failure preserved the resident layer on retry.

To repeat the feed-forward experiment, run the following on an idle app page with enough memory for the fixture and its RAM cache. Pass `{ reverse: true }` to reverse the sweep. Compare the same device, model, cache budget and prompt against [the version before weight streaming](https://github.com/BxMattOG/DS4Web/tree/2db9ebf) for real-world results.

```js
const { traceGemmaStreaming } = await import("./gemma4-stream-trace.js")
console.table(await traceGemmaStreaming())
```

The cache still protects dense tiles from scan eviction. Compare protecting complete sequential layer groups with the existing first-come tile policy. Account for the vocabulary head separately. For partial budgets, consider storing the nonresident tail in RAM first while preserving a way to reload GPU tiles after eviction.

### 3. Share rotary position tables

Gemma 4 12B uses two rotary position embedding (RoPE) schedules. Each group of six layers has five sliding layers with 256-wide heads and one global layer with 512-wide heads. The global layers also use proportional frequency factors from the model. The same schedule at the same absolute positions produces the same sine and cosine pairs, regardless of which layer consumes them.

[The decoder](../gemma4-layer.js) now builds [one table per schedule](../gemma4-rope.js) for the batch. The CPU uses double-precision pairs for both queries and keys, preserving its original rounding. Fused layers share a float32 upload per schedule across WebGPU submissions. Partial residency can use both representations in one batch. The host path also benefits during paged decode and on short prompt tails. The fully resident decoder already shares rotations within a step.

- Tables belong to one decoder and one sequence of absolute positions. A different sequence or a commit invalidates the CPU lookup. The next fused batch returns the previous GPU buffers to scratch. Ending prefill, cancelling or failing a fused pass frees the retained buffers. An allocation retry can upload temporary copies.
- At the real 12B widths, a 96-row text batch needs **576 KiB** for the two double-precision tables and **288 KiB** for the corresponding GPU buffers. A 32-row batch uses one third as much. These figures exclude temporary upload arrays, idle scratch and KV.

#### Measured prefill work

The comparison with [89be816](https://github.com/BxMattOG/DS4Web/tree/89be816) used the reduced-width 48-layer fixture on Chromium 156 with SwiftShader. Each cache budget ran cold and warm, recomputing a 73-token prompt in batches of 32, 32 and 9 before generating three greedy tokens. In every matched run, token IDs, the last prompt hidden row and live KV bytes agreed. Prefill submissions and readbacks stayed the same.

| Warm GPU weight cache | Sine/cosine pairs | RoPE writes | RoPE bytes written | All prefill `writeBuffer` bytes |
| --- | ---: | ---: | ---: | ---: |
| Disabled | 32,704 → 876 | 0 → 0 | 0 → 0 | 1,439,744 → 1,439,744 |
| 84,672 B, 16 layers | 27,448 → 876 | 48 → 6 | 42,048 → 7,008 | 1,053,472 → 1,018,432 |
| 4 MiB, all layers and head | 16,352 → 876 | 144 → 6 | 130,816 → 7,008 | 247,552 → 123,744 |

The fixture has 8-wide sliding and 16-wide global heads, so the two schedules need `73 × (8 + 16) / 2 = 876` pairs. Previously every fused layer computed one set of pairs and each paged layer computed two. The six warm uploads cover both schedules in all three batches. Counts exclude initial output scoring and decode.

**12B transfer estimate.** At full fusion the old phase uploads totaled `(40 × 256 + 8 × 512) × 4 = 57,344` bytes per prompt token. Sharing reduces that to `(256 + 512) × 4 = 3,072` bytes. Across 4,096 fully fused prompt tokens that saves **212 MiB** of requested uploads. With just the first 16 layers fused, the estimate is **60 MiB**. Fewer fused batches, evictions and retries change these savings. Real hardware latency and throughput remain unmeasured.

To reproduce the upload counts, run the following in the idle app’s developer console. For the control, copy only [gemma4-trace.js](../gemma4-trace.js) into a checkout of `89be816` and repeat in a fresh page. The trace counts writes to the QKV shader’s rotation binding once per upload. The [Node tests](../gemma4-rope.test.mjs) check trigonometric call counts on the host path and exact values at both 12B widths.

```js
const { traceGemma } = await import("./gemma4-trace.js")
const runs = await traceGemma({ measureRope: true })
console.table(runs.map(({ gpuLimit, run, prefill }) => ({
    gpuLimit, run, ...prefill.rope, prefillBytes: prefill.writeBytes
})))
```

### 4. Packed feed-forward projections

Gate, up and down matrices account for **71.3% of uniform projection weight bytes**. The [portable Q4_0 and Q8_0 kernels](../gemma4-packed.wgsl) reuse each unpacked weight across eight tokens for aligned batches and for batches over 32 rows. In an uneven wide batch, the final group reads the last eight valid inputs and writes only the outputs that earlier groups did not cover. This repeats at most seven rows of arithmetic and keeps bounds checks out of the inner loop. Short uneven batches use groups of up to four. Single-token projections use a scalar accumulator. The 32 lanes reduce their sums in two stages with two workgroup barriers, down from six, preserving the original addition order. These projection changes also apply to attention matrices and the output head.

The gate projection runs first. The up projection reads the matching gate element and writes `GELU(gate) × up` back into that element. Each output has one writer. This works even when the two matrices use different packed formats or stream through different tile boundaries. It saves one activation dispatch and **60 KiB of scratch per input token** at width 15,360, or **1.875 MiB** at 32 rows. Standalone blocks also save one queue submission. Layers already grouped into one compute pass keep their submission count.

The [scheduler](../flash-kernels.js) keeps the existing 16 × 16 tiled prefill and Intel Xe-LPG paired Q4_0 paths on eligible adapters. Tiled prefill, unpacked up projections and [subgroup decode](../gemma4-resident.js) retain a separate activation. The measurements below cover the portable path.

#### Two-row FFN prefill

The [dedicated benchmark](BENCHMARK.md#testing-two-row-ffn-prefill) tests reuse in the other dimension of the matrix. The existing portable kernel shares each unpacked weight across eight tokens. The [two-row shader](../gemma4-packed.wgsl) also uses each input vector for two adjacent Q4_0 output rows. Each 32-thread workgroup now computes 16 outputs. This halves the number of input vector loads in the shader for complete row pairs. Physical memory traffic depends on caching and compiler behavior.

The tradeoff is twice as many accumulators per lane and 2 KiB of workgroup memory for partial sums, up from 1 KiB. Each row keeps the same summation order as the portable eight-token kernel. When a weight tile ends on an odd row, the workgroup reads the last row twice and stores it once. The last token group can overlap earlier inputs. Only the new tokens write outputs, so the up projection applies the in-place activation once.

**Synthetic measurements.** Linux Chromium 156 with SwiftShader, profiling off, six measured rounds after cold setup and warm-up. The schedule rotated and reversed the order of the three variants. Default repeat ran the automatic path a second time in each round. The table shows median wall time including submission and readback. The first row used the full 3,840 → 15,360 → 3,840 gate, up, GeGLU and down block with 99,532,800 bytes of resident Q4_0 weights. The remaining rows used a single 3,840 → 65 projection to test different token tails and an unpaired output row.

| Workload | Default ms | Default repeat ms | Two rows ms | Change from default |
| --- | ---: | ---: | ---: | ---: |
| Full FFN, 8 tokens | 6,401.05 | 6,471.10 | 3,720.00 | −41.9% |
| Projection, 48 tokens | 72.65 | 81.70 | 44.10 | −39.3% |
| Projection, 49 tokens | 91.50 | 95.75 | 55.95 | −38.9% |
| Projection, 52 tokens | 80.05 | 86.95 | 55.65 | −30.5% |
| Projection, 55 tokens | 86.55 | 97.95 | 46.90 | −45.8% |
| Projection, 96 tokens | 140.90 | 146.05 | 95.45 | −32.3% |

Two rows beat both controls in all six full-block rounds. All 184,320 measured candidate outputs matched the warmed default. Peak live application buffer sizes stayed at 100,399,152 bytes for each setting. The narrower projections matched the portable default exactly and differed from an independent scalar reference by at most 4.77 × 10⁻⁷.

**Longer prompts.** A separate fully resident two-layer fixture used FP32 KV and four outputs per turn. The 244-token opening ran batches of 96, 96 and 52. The 241-token follow-up reused 96 tokens and ran 96 and 49. All 144 measured greedy IDs matched, with zero difference in prompt logits and final hidden rows. Peak live buffer sizes matched across variants.

| Turn | Default tok/s | Default repeat tok/s | Two rows tok/s | Default → two rows, first token ms |
| --- | ---: | ---: | ---: | ---: |
| Opening | 73.82 | 70.78 | 78.36 (+6.1%) | 3,322.35 → 3,122.35 |
| Follow-up | 62.30 | 60.61 | 63.40 (+1.8%) | 2,335.45 → 2,295.10 |

The two-row shader beat both controls for prefill throughput in four of six rounds on each turn. The follow-up gain was smaller than the difference between the identical controls. These timings describe a software adapter and a small generation fixture. Confirm throughput and accuracy with the full model on each target GPU before changing defaults.

**Fallback checks.** With one of two layers resident, three rounds gave mixed results. The 148-token opening went from 108.31 to 102.23 tok/s (−5.6%) and the follow-up with 141 fresh tokens from 62.63 to 73.38 tok/s (+17.2%). The second control reached 94.79 and 63.23 tok/s respectively. The two-row setting beat both controls in just one of six turn comparisons. All 72 output IDs and prompt scores matched. Additional checks covered fully paged FP16 KV, RAM streaming, odd weight tiles, Q8_0 fallback and token counts up to 192. On a reduced FFN with the tiled reference enabled, the largest difference from tiled output was 1.68 × 10⁻⁸. The two portable kernels matched exactly.

**Tiled versus portable arithmetic.** With the tiled projection explicitly enabled on SwiftShader, the full-size eight-token gate differed from the tiled reference by at most 4.29 × 10⁻⁶. On two synthetic prompts the maximum logit difference was 5.96 × 10⁻⁸ and the greedy IDs matched. Comparing the two portable variants directly gave zero difference for the gate, prompt scores and hidden states. These checks cover arithmetic on the software adapter. A hardware run is still needed on NVIDIA.

#### Partial prefill tiles

The [tiled projection](../gemma4-packed.wgsl) normally computes two dot products per lane and vector, covering 16 tokens in a group. With 52 fresh rows, its fourth group holds four valid tokens. The [Partial prefill tiles experiment](BENCHMARK.md#testing-partial-prefill-tiles) makes the last group stage only the valid rows and skip unused accumulators when 1–8 rows remain. All lanes continue to unpack weights and reach both barriers. The valid dot products keep their original order. Dispatch counts, weight traffic and shared buffer sizes stay fixed.

At 52 rows the shader evaluates 52 of the original 64 token slots per output row, a reduction of **18.75%** in dot products. The device still schedules four workgroups per 16 output rows. The timing impact depends on unpacking, synchronization, lane utilization and the cost of the new branch in full groups.

**Isolated final group.** Chromium 156 on Linux with SwiftShader, GPU timestamps, Q4_0, 3,840 input columns and 128 output rows. The test dispatched just one group along the token dimension with weights and inputs already resident, alternating both pipeline specializations for 16 measured pairs after two warm-ups. These small row counts represent the last group of a larger batch. Ordinary batches below eight rows keep the portable kernel.

| Valid tokens | Default median ms (range) | Compact median ms (range) | Median change | Faster pairs |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 46.06 (32.79–50.34) | 21.31 (15.19–27.03) | −53.7% | 16/16 |
| 4 | 40.21 (32.61–50.96) | 25.93 (21.91–59.90) | −35.5% | 15/16 |
| 8 | 34.98 (31.42–46.83) | 30.54 (24.88–40.17) | −12.7% | 16/16 |
| 16, full group | 35.40 (30.29–55.90) | 36.23 (33.13–53.53) | +2.3% | 5/16 |

**Complete token batch, same 128 output rows.** With 52 inputs the four groups together took 169.0 ms (136.1–317.0) versus 138.7 ms (122.3–296.5), a 17.9% drop in the median over 16 pairs. The compact pipeline won 11 pairs. The 49-, 56- and 65-row medians fell 10.9%, 8.6% and 18.6%. Forcing the specialization on fully filled 48- and 64-row batches raised medians 13.7% and 8.0%. The scheduler always keeps the baseline pipeline for those batches.

**Whole FFN blocks.** The same software adapter ran deterministic Q4_0 weights against [132638d](https://github.com/BxMattOG/DS4Web/tree/132638d). The harness explicitly requested the subgroup feature to exercise the shared-memory tile on SwiftShader. Each batch used one warm-up per version and alternating warm pairs. Timings include gate, up, GeGLU, down, submission and readback. The embedding width was 3,840 with a reduced hidden width of 64. Eight measured pairs gave these wall times.

| Fresh rows | Default median ms (range) | Experiment median ms (range) | Median change |
| ---: | ---: | ---: | ---: |
| 48, control | 842 (682–1,138) | 775 (739–1,029) | −8.0% |
| 49 | 1,208 (934–1,675) | 1,183 (1,044–1,466) | −2.0% |
| 52 | 959 (821–1,265) | 992 (876–1,449) | +3.4% |
| 56 | 1,351 (1,035–1,698) | 1,166 (883–1,271) | −13.7% |
| 64, control | 1,232 (887–1,738) | 1,166 (1,021–1,410) | −5.4% |
| 65 | 1,247 (1,167–1,384) | 1,381 (1,031–1,644) | +10.8% |

The first 48-row calls took 4.53 and 3.61 seconds respectively, including setup and sharing the cache. A second fixture at width 256 and hidden width 512 used ten pairs and also showed mixed results. The 52-row median rose 13.2% while the 56-row median fell 14.8%. Even the inactive 47- and 63-row controls varied by over 20%. The smaller group saved work in isolation, but the complete blocks show no reliable overall gain on this software adapter.

Every checked output matched the original GPU path exactly, including streamed Q4_0 and Q8_0 blocks and projections with uneven weight tiles. The largest absolute difference from the scalar reference across both timestamp tests was 3.10 × 10⁻⁶.

The two-layer synthetic generation check enabled tiled prefill in the harness while retaining portable decode on SwiftShader. All 256 measured output IDs, prompt logits and final prompt hidden rows matched the warm default for their turn. Tests covered full, partial and paged FP32 KV runs, plus FP16 KV with 96 + 52 fresh rows and a 20-row follow-up suffix. Keep the experiment in Benchmark pending physical GPU measurements with the full hidden width of 15,360 and a real GGUF.

#### Feed-forward timings

The [benchmark](../gemma4-ffn-trace.js) compared [2d6eebd](https://github.com/BxMattOG/DS4Web/tree/2d6eebd) with this change in Chromium 156 on Linux using **SwiftShader**, a software WebGPU adapter. Both revisions shared a device and deterministic synthetic weights. Each batch had one untimed warm-up per revision, followed by alternating pairs of runs. Each time covers a complete standalone gate, up, activation and down block, including allocations, submission and final readback. Every output element matched across revisions. In the [Gemma self-test](../gemma4-probe.js), streamed Q4_0, Q8_0 and mixed blocks with 1, 8, 9 and 16 rows differed from the scalar reference by at most 6.98e-10.

**Full 12B matrix dimensions** use 3,840 input and output columns and 15,360 hidden units. Times are medians of four warm calls per revision. A cached Q4_0 block reads 99,532,800 logical weight bytes per call and Q8_0 reads 188,006,400. For the RAM stream, each call stages all 99,532,800 bytes again with GPU weight caching disabled. The optimization leaves these byte counts unchanged. Compare revisions within each row, as different rows used separate browser sessions.

| Format | Weights | Tokens | Before → after, ms | Time saved | Submissions |
| --- | --- | ---: | ---: | ---: | ---: |
| Q4_0 | GPU cache | 1 | 6,414.80 → 3,017.65 | 53.0% | 4 → 3 |
| Q4_0 | GPU cache | 8 | 12,863.15 → 8,384.65 | 34.8% | 4 → 3 |
| Q8_0 | GPU cache | 1 | 5,917.90 → 2,959.20 | 50.0% | 4 → 3 |
| Q8_0 | GPU cache | 8 | 10,755.25 → 8,273.65 | 23.1% | 4 → 3 |
| Q4_0 | RAM stream | 1 | 5,841.50 → 2,931.90 | 49.8% | 7 → 6 |
| Q4_0 | RAM stream | 8 | 11,576.85 → 8,828.65 | 23.7% | 7 → 6 |

The Q4_0 eight-token calls with cached weights ranged from 11.41 to 14.89 seconds before and 7.42 to 8.62 seconds after. Q8_0 showed more overlap at eight tokens, with ranges of 10.22–12.20 and 7.58–11.57 seconds respectively. All four single-token calls for each new kernel were faster than the fastest corresponding control.

**Reduced hidden width** uses 512 hidden units with the same 3,840 input and output columns. Medians cover six warm calls per revision with GPU-cached weights. This smaller case includes the original 32-token prefill batch.

| Format | Tokens | Before → after, ms | Time saved |
| --- | ---: | ---: | ---: |
| Q4_0 | 1 | 345.75 → 155.15 | 55.1% |
| Q4_0 | 8 | 663.15 → 476.25 | 28.2% |
| Q4_0 | 32 | 2,612.90 → 1,838.15 | 29.7% |
| Q8_0 | 1 | 319.30 → 164.50 | 48.5% |
| Q8_0 | 8 | 688.05 → 482.50 | 29.9% |
| Q8_0 | 32 | 2,580.40 → 1,989.25 | 22.9% |

**Generation check.** The two-layer fixture uses the [same workload as the operation trace](#webgpu-operation-counts). Each revision ran one warm-up and ten measured replies per budget in alternating order. Each reply recomputed the 73-token prompt and emitted eight greedy tokens. Decode spans the first through last ID, including resident setup. Token IDs, the last prompt hidden row and live KV bytes matched in every pair. Times are medians in milliseconds.

| GPU weight cache | Prefill, before → after | Seven decode steps, before → after |
| --- | ---: | ---: |
| Disabled | 751.30 → 604.15 | 581.05 → 438.20 |
| 6 KiB, first layer | 830.60 → 852.40 | 470.55 → 367.55 |
| 4 MiB, both layers and head | 920.80 → 856.20 | 262.35 → 238.95 |
| 6 KiB, independent repeat | 763.85 → 670.10 | 400.00 → 329.95 |

With one layer resident, prefill took 2.6% longer in the first comparison and 12.3% less time in a fresh browser session. The direction varied, so a prefill speedup for partial residency remains uncertain. Decode took 21.9% and 17.5% less time respectively. Across the 20 warm pairs, the new code was faster on 14 prefills and 16 decodes.

These software timings cannot predict 12B tokens per second on a physical GPU. Test register pressure, occupancy and memory bandwidth on the target adapter, including short tails. Use [Diagnostics](#measure-on-your-device) for model throughput.

#### Reproduce the comparison

To repeat the standalone feed-forward measurements, serve two clean snapshots on the same origin. From the repository root with this change checked out, run the following in a POSIX shell.

```sh
bench=$(mktemp -d)
mkdir "$bench/baseline" "$bench/candidate"
git archive 2d6eebd | tar -xf - -C "$bench/baseline"
git archive HEAD | tar -xf - -C "$bench/candidate"
python3 -m http.server 8800 --bind 127.0.0.1 --directory "$bench"
```

Open [the candidate](http://127.0.0.1:8800/candidate/) and run these calls in the developer console with the page idle. The full-size cases can take several minutes on a software adapter. For a single revision, use the regular app page and omit `control`. No model files are needed.

```js
const { createFlashKernels: control } = await import("../baseline/flash-kernels.js")
const { traceGemmaFfn } = await import("./gemma4-ffn-trace.js")
for (const q8 of [false, true]) {
    console.table(await traceGemmaFfn({ control, q8, fullSize: true, runs: 4 }))
    console.table(await traceGemmaFfn({ control, q8 }))
}
console.table(await traceGemmaFfn({ control, fullSize: true, streamed: true, runs: 4 }))
```

### 5. Batch embedding reads

[Gemma prefill](../gemma4-engine.js) groups text positions by token ID within each batch. Up to four readers take the next distinct ID as soon as one finishes. Each row goes through the usual [GGUF read and dequantization](../weight-layout.js) and [embedding scale](../gemma4-layer.js) once. All positions for that ID share the resulting read-only vector. The first layer still receives the full sequence in prompt order. Image, video and audio rows keep their position-specific values, even when their placeholder IDs match.

The index lasts for one batch. A repeated ID in another batch needs another read. A reused KV prefix skips the corresponding prompt work entirely. Cancellation or a failed read stops scheduling new slices. Already issued file reads can finish. Decode and assistant verification use their existing paths.

#### Embedding measurements

We used Chromium 156 on Linux, synthetic GGUF files in the browser’s origin-private file system and two logical CPUs. The [embedding benchmark](../gemma4-embedding-trace.js) reads a 1,024-row table at the 12B embedding width of 3,840. A preliminary sweep on 96 unique rows tested 1, 2, 4, 8, 16 and 32 concurrent reads. Four gave the lowest Q4_0 median (79.7 ms) and a Q8_0 median of 65.4 ms, close to the lowest at 32 readers (63.3 ms).

The table shows median milliseconds across 12 warm runs per mode, with ranges in parentheses. Run zero warmed all three modes. Each subsequent run rotated their order. The serial control reads every position, the middle column reads each distinct ID once in sequence, and the final column also overlaps file reads. The benchmark checks every embedding value, read count and concurrency limit. Timings exclude file creation, tokenization and transformer layers.

| Type | Prompt | Batch limit | Reads | Serial, ms | Deduplicated, ms | Four readers, ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Q4_0 | 73, repeated | 32 | 73 → 27 | 60.9 (49.3–82.8) | 21.6 (18.0–30.2) | 16.1 (13.8–23.6) |
| Q4_0 | 73, repeated | 96 | 73 → 19 | 73.7 (55.1–139.7) | 16.4 (12.9–20.5) | 15.1 (10.2–18.4) |
| Q4_0 | 32, unique | 32 | 32 → 32 | 35.2 (25.1–41.6) | 33.4 (27.5–43.4) | 30.7 (18.1–37.0) |
| Q4_0 | 96, unique | 96 | 96 → 96 | 105.0 (90.3–123.4) | 101.9 (79.7–121.2) | 76.6 (60.3–92.9) |
| Q8_0 | 73, repeated | 32 | 73 → 27 | 77.7 (57.9–93.1) | 29.3 (24.0–36.3) | 24.5 (17.8–31.1) |
| Q8_0 | 73, repeated | 96 | 73 → 19 | 76.7 (72.9–97.6) | 20.7 (18.4–35.0) | 16.5 (13.1–19.2) |
| Q8_0 | 32, unique | 32 | 32 → 32 | 35.4 (29.0–102.2) | 37.0 (30.7–41.5) | 29.6 (22.6–36.3) |
| Q8_0 | 96, unique | 96 | 96 → 96 | 103.2 (84.6–124.1) | 108.9 (69.7–117.2) | 73.3 (54.3–82.2) |

The 73-token prompt repeats `hello ` 24 times inside the fixture’s chat template. Its three 32-row batches contain 9, 11 and 7 distinct IDs. At a batch limit of 96, all 19 distinct IDs fit in one batch. The unique cases isolate the effect of overlapping reads. The timing ranges reflect browser scheduling and warm local storage. Direct embedding reads are separate from the projection weight counters.

#### Generation measurements with batched embeddings

We compared [the serial version](https://github.com/BxMattOG/DS4Web/tree/b1d61b3) and the new path on one SwiftShader WebGPU device per session. Both used the same two-layer GGUF fixture with 32-component Q8_0 embeddings, a 6 KiB GPU weight cache, 4 MiB RAM cache, one resident layer, 32-row batches and eight greedy outputs. Each build kept its own weights warm. Each reply started with an empty prompt cache and disk checkpoints off.

| Prompt and KV | Warm pairs | Reads | Prefill, ms | Time to first ID, ms | Next seven steps, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 73, FP32 | 20 | 73 → 27 | 656.6 (561.2–746.0) → 613.6 (502.4–830.6) | 665.6 (569.9–756.2) → 623.6 (508.9–843.6) | 252.7 (228.0–323.4) → 254.4 (219.2–397.4) |
| 74, FP32 | 12 | 74 → 66 | 644.6 (564.5–795.3) → 594.1 (494.4–684.1) | 655.4 (572.1–805.4) → 604.0 (501.7–693.2) | 277.2 (210.2–294.5) → 244.2 (214.9–317.8) |
| 73, FP16 | 4 | 73 → 27 | 636.6 (559.0–672.6) → 566.9 (546.0–600.4) | 646.1 (567.1–679.4) → 576.3 (552.6–611.0) | 242.0 (221.6–279.4) → 252.1 (233.8–273.3) |

The first ID timing starts at generation after model setup. Prefill excludes output scoring. The repeated prompt used two sessions of ten warm pairs with initialization order reversed. The 74-token prompt used 48 distinct letters plus the chat template. Each two-pair block ran both orders. All 36 warm pairs and four cold pairs matched on generated IDs, final prompt hidden states, live KV bytes and GPU submission counts.

For the repeated FP32 prompt, median warm prefill fell 6.5% and median time to first ID fell 6.3%. The 74-token FP32 prompt took 7.8% less time for both. The cold prefill results varied. In the two repeated FP32 sessions they were 1,931 → 1,774 ms and 1,844 → 1,860 ms, respectively. The 74-token cold pair took 1,557 → 1,493 ms and the FP16 cold pair took 2,143 → 2,133 ms. The FP16 sample is small. Decode medians moved in both directions, including a 4.2% increase in the FP16 sample. These software measurements cannot establish 12B throughput on physical GPUs.

To repeat the isolated measurements, run the following in the idle app’s developer console. The trace creates and removes a unique temporary GGUF file. For a paired FP32 generation check, use the [two-snapshot trace](#investigating-fp32-partial-residency) with `b1d61b3` as the baseline. That check uses an in-memory fixture, so the file latency can differ.

```js
const { traceGemmaEmbeddings } = await import("./gemma4-embedding-trace.js")
for (const q8 of [false, true]) console.table(await traceGemmaEmbeddings({ q8 }))
```

### 6. Wider text batches

A 4,096-token prompt needs **43 passes through the model instead of 128** on eligible portable devices. Each pass applies all 48 layers to one batch. At uniform Q4_0, each pass scans 5.710 GiB of logical layer weights. That is **730.9 → 245.5 GiB** over the prompt, excluding embeddings and the final vocabulary projection. Weights already cached on the GPU contribute to that count. Real upload savings depend on cache hits, and the number of query/key pairs is unchanged.

Two scheduling ideas informed this change.

- [DwarfStar’s `m5_prefill_cap` planner](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/ds4.c#L1285-L1294) spreads expert loading over a larger batch and caps it by dispatch and context limits. Dense Gemma can similarly reuse each loaded projection tile across more prompt rows.
- [WebLLM](https://github.com/mlc-ai/web-llm/blob/1cb0d599d09b13b9af53cb2c5b30b26f83405773/src/llm_chat.ts#L1308-L1329) fills [bounded chunks](https://github.com/mlc-ai/web-llm/blob/1cb0d599d09b13b9af53cb2c5b30b26f83405773/src/support.ts#L278-L330) and tracks KV progress per chunk. DS4Web already chunks prompts. It now uses the existing 96-row tiled limit for portable text prefill too, with a small adjustment for the final batch.

[Batch selection](../gemma4-engine.js) applies to the unevaluated suffix after a prefix restore. The [device](../flash-kernels.js) needs 128 invocations along X, at least 12,288 workgroups per dimension and a 16 MiB storage binding. A 96-row 12B feed-forward activation uses 5.625 MiB, up from 1.875 MiB. The [sliding KV rings](#estimates-for-gemma-4-12b) also need extra space. The 1 GiB GPU KV ceiling stays in place. If the device or host KV budget falls short, the engine keeps 32-row text batches. Media turns retain their existing boundaries.

For 97 rows, the scheduler chooses **88 + 9**. A 96 + 1 split would leave one token below the eight-row fusion minimum. The new split keeps both batches eligible and preserves the same pass count. If a wide evaluation still exhausts WebGPU memory after the usual retries, the engine discards GPU scratch and uncommitted host KV, then continues from the last committed position at 32 rows. Cancellation and validation errors propagate.

#### Measured prefill time

We compared [PR #10 on main](https://github.com/BxMattOG/DS4Web/tree/6318ede) with wider batches on Chromium 156, Linux and SwiftShader, a software WebGPU adapter pinned to two logical CPUs. Each scenario used a fresh browser session, a synthetic two-layer GGUF in browser storage, separate 4 MiB RAM caches and eight greedy outputs. Both versions recomputed the entire prompt with no checkpoint. The 73-token prompt repeats `hello ` 24 times. The 96- and 97-token cases use 70 and 71 copies of `x` before chat formatting.

The table reports median milliseconds for prefill, excluding first-token scoring. Each pair ran both versions on one device. The first version in each two-pair block was randomized and the next pair reversed the order. The cold call and first call with warm weights are shown separately below for the 73-token partial case.

| GPU weight cache | KV | Tokens | Batches | Submits / maps | Median prefill, ms | Faster pairs |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| Disabled | FP32 | 73 | 3 → 1 | 45 / 24 → 15 / 8 | 534.50 → 461.05 | 5 / 6 |
| 6 KiB, one layer | FP32 | 73 | 3 → 1 | 24 / 15 → 8 / 5 | 711.25 → 631.10 | 8 / 10 |
| 6 KiB, one layer | FP32 | 96 | 3 → 1 | 24 / 15 → 8 / 5 | 812.35 → 771.95 | 7 / 10 |
| 6 KiB, one layer | FP32 | 97 | 4 → 2 | 39 / 23 → 16 / 10 | 867.35 → 825.25 | 8 / 10 |
| 4 MiB, full | FP32 | 73 | 3 → 1 | 3 / 3 → 1 / 1 | 728.70 → 653.45 | 6 / 6 |
| 6 KiB, one layer | FP16 | 73 | 3 → 1 | 24 / 15 → 8 / 5 | 619.10 → 545.40 | 6 / 6 |

**Startup matters.** With one resident layer and 73 tokens, median time to the first token fell from 722.15 to 641.70 ms. Cold prefill took 2,438.4 → 1,348.8 ms, but the first warm prefill took 830.1 → 1,182.4 ms. A single cold batch can populate the cache without running a fused layer, deferring its first use until the next prompt. Each startup comparison is a single pair. Results vary by session and adapter.

All eight greedy IDs matched in all 60 pairs, including startup. Live KV and the final prompt hidden row matched byte for byte in 38 of the 48 steady-state pairs. The 97-token split changed which rows used fused kernels, with small FP32 differences in all ten pairs. Across all scenarios and startup runs the largest absolute differences were 2.38e-6 in KV and 2.32e-6 in the final prompt hidden row.

**Streamed feed-forward block.** We also timed synthetic Q4_0 projections with the 12B input and output width of 3,840, reduced hidden width of 512, and GPU weight caching disabled. With 73 or 96 tokens, RAM-to-GPU staging fell from 9,953,280 to 3,317,760 bytes and submissions from nine to three. Every output element matched in both cases. Across four alternating warm pairs per size, median time fell **4,001.40 → 3,670.05 ms** at 73 tokens and was nearly flat at 96 tokens (**4,503.55 → 4,482.70 ms**). An earlier shader that masked inputs inside the packed loop slowed the 73-token block by 5.3%. The final shader overlaps the last eight inputs instead. The full 12B model and physical GPU throughput remain unmeasured.

#### Reproduce the chunk measurements

Run the [operation trace](../gemma4-trace.js) from the idle app. The 32-row control shares warm weights with the wide run. The older trace modes pin 32 rows so their multi-batch comparisons remain reproducible.

```js
const { traceGemma } = await import("./gemma4-trace.js")
const runs = await traceGemma({ compareChunks: true })
console.table(runs.map(({ gpuLimit, run, prefill }) => ({ gpuLimit, run, ...prefill })))
```

For the streamed block comparison, follow the [two-checkout instructions](#reproduce-the-comparison) using `6318ede` as the baseline. Run each size on an idle candidate page.

```js
const { createFlashKernels: control } = await import("../baseline/flash-kernels.js")
const { traceGemmaFfn } = await import("./gemma4-ffn-trace.js")
for (const batch of [73, 96]) {
    console.table(await traceGemmaFfn({ control, batches: [batch], chunked: true, streamed: true, runs: 4 }))
}
```

#### Experimental wide prefill

**Widen Gemma prefill** is off by default. In text chat without an assistant, the [scheduler](../gemma4-engine.js) first restores any matching prompt prefix. It considers the remaining tokens only when the GPU weight budget is positive and smaller than the combined layer projections. It uses each tensor's actual type and excludes the vocabulary head, which runs just once at the end of prefill. The budget is an estimate of residency. It cannot tell which tiles are already warm.

Starting at 96 rows, the scheduler tries 128, 160 and 192 in order. A cap must save at least one pass over the current best and fit both the device and host KV budgets. The smallest cap with the fewest passes wins. Protected rewind pages keep priority. A WebGPU allocation failure rolls back only uncommitted rows and retries at 96 and then 32 if needed. The 1 GiB GPU KV limit and decode policy stay unchanged.

| Fresh tokens | Chosen cap with headroom | Passes, default → adaptive | Estimated reduction in layer uploads |
| ---: | ---: | ---: | ---: |
| 76 | 96 | 1 → 1 | 0 GiB |
| 156 | 160 | 2 → 1 | 3.71 GiB |
| 193 | 128 | 3 → 2 | 3.71 GiB |
| 615 | 160 | 7 → 4 | 11.13 GiB |
| 4,096 | 192 | 43 → 22 | 77.91 GiB |

These estimates assume uniform Q4_0 and 2 GiB of useful layer cache hits on every pass through 5.710 GiB of projections. Actual traffic depends on the GGUF, cache contents and driver. No 12B throughput was measured here.

One FP32 FFN activation at 96, 128, 160 or 192 rows takes 5.625, 7.5, 9.375 or 11.25 MiB respectively. The 192-row path needs up to 23,040 workgroups per dimension. For global [paged attention](../gemma4-attention.js), 192 queries plus the result and readback buffers already need about 18 MiB. Wide text batches allow up to 32 MiB for that operation so it can still process eight KV pages at once. Each binding must fit the device limit. The regular 16 MiB path remains in use for smaller batches and media.

**Synthetic results.** Chromium 156 on Linux, SwiftShader pinned to two logical CPUs, portable kernels, a two-layer synthetic GGUF, 6 KiB GPU weight cache (one layer), 4 MiB RAM cache, 512-byte weight tiles and 1 KiB stream windows. The [control](https://github.com/BxMattOG/DS4Web/tree/9bff048) and candidate alternated order on one device with separate warm caches. The table excludes the cold run and first warm-up per setting. Each turn emitted four greedy tokens. Times are median milliseconds from prefill start to its end. Live buffer peaks include persistent GPU buffers and exclude browser and driver overhead.

| Case | Pairs | Actual batches | Prefill ms | Readbacks | Peak live buffer bytes | Faster pairs |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| FP32 opening | 6 | 76 → 76 | 697.45 → 718.80 | 5 → 5 | 207,688 → 207,656 | 2/6 |
| FP32 follow-up | 6 | 96 + 60 → 156 | 2,803.60 → 2,666.15 | 10 → 5 | 333,000 → 421,288 | 5/6 |
| FP16 follow-up | 2 | 96 + 60 → 156 | 2,646.40 → 2,633.55 | 10 → 5 | 301,832 → 386,280 | 1/2 |
| FP32 longer prompt | 4 | 96 + 88 + 9 → 128 + 65 | 2,553.85 → 2,511.65 | 15 → 10 | 391,432 → 390,360 | 4/4 |
| FP32 with paged fusion | 2 | 96 + 93 → 189 | 2,597.50 → 2,573.55 | 8 → 4 | 403,480 → 511,264 | 1/2 |

The follow-up reused 72 of 228 tokens. FP32 prefill time fell **4.9%** while peak live buffer bytes rose **26.5%**. Streamed projection weights fell from 10,224 to 5,112 bytes, with zero weight-cache file reads. Both precisions produced identical follow-up logits, final hidden rows, visible KV and greedy IDs against their respective warm controls. Across these measured rows the largest absolute prompt logit difference was 8.94e-8 on the 193-token case. Greedy IDs always matched.

In a separate four-round cap sweep the 156-token follow-up took 2,838.70, 2,867.25, 2,651.85 and 2,615.55 ms at caps of 96, 128, 160 and 192. The last two execute the same 156-row batch. Timing differences with identical work illustrate run-to-run noise. A fully cached control kept 96 + 60 and took 2,101.10 → 2,265.80 ms in two pairs. With **zero GPU weight cache**, widening 96 + 91 to 187 in an early experiment slowed prefill from 2,070.05 to 2,331.25 ms across two pairs despite halving streamed bytes. Adaptive chat keeps the usual cap with either zero or full caching.

The [streamed FFN trace](../gemma4-ffn-trace.js) also tested 156 inputs at the 12B embedding width of 3,840 with the hidden width reduced to 512. A single batch cut Q4_0 uploads from 6,635,520 to 3,317,760 bytes and submissions from six to three. Every output element matched. Median block time fell **5.8%**, from 8,408.05 to 7,920.45 ms, with three wins in four alternating warm pairs.

A separate attention check used 16 query heads, 1,024 FP32 KV rows and the 12B head widths. Each query could see one known value at a different position. For 192 queries, increasing the temporary window budget from 16 to 32 MiB reduced global attention submissions from eight to one and sliding-layout submissions from three to one. All returned values matched. This checks page handling at the full widths. It does not time the cost of a long causal softmax.

To reproduce the prompt lengths in [Benchmark → Wide prefill](BENCHMARK.md#testing-wide-prefill), use **Synthetic · partial**, FP32, four outputs and complete token replay. Generate the two JSON arrays in a JavaScript console. The dialog shares warm weights across variants and uses production stream windows, so submission counts and timings can differ. Repeat on the target GPU with real model weights and prompts before enabling this in chat.

```js
const ids = (n, seed) => Array.from({ length: n }, (_, i) => 275 + (seed + i * 47 + (i % 13) ** 2) % 90)
const opening = [2, ...ids(75, 0)]
JSON.stringify(opening)
JSON.stringify([...opening.slice(0, 72), ...ids(156, 17)])
```

#### Experimental four-query prefill

The default [attention shader](../gemma4-attention.wgsl) already streams scores through an online softmax. Its prefill workgroup handles one query and one head. The [four-query shader](../gemma4-query-tile.wgsl) stages four queries for the same head and uses a four-component vector to share each K and V read. Each query keeps its own causal or sliding span, running maximum, denominator and weighted sum. Dot products keep the existing FP32 addition tree with two reduction barriers. Softmax updates stay in key order. No attention score matrix or extra persistent KV allocation is needed.

This option applies to text batches of at least eight rows without an MTP assistant. It leaves the single-token decode kernels and weight placement unchanged. It uses 128 invocations and about 10.2 KiB of workgroup memory. Devices reporting less than 11 KiB or insufficient workgroup limits use standard attention. A failed shader build falls back before the batch modifies KV. The shader loads on the first eligible batch and shares one pipeline per KV precision between the following paths.

- Fused layers read the sliding ring or global buffer and write normalized outputs in the existing layout.
- Paged attention uses the same upload windows, summary layout and chronological host merge as before. Short histories below 128 keys also use the tiled shader when there are at least eight queries. The short-prompt comparison includes this scheduling change.

The option defaults to off. Switching modes invalidates in-memory prompt reuse. Disk checkpoints distinguish the setting independently of KV precision and paged fusion. Use [Benchmark → Four-query prefill](BENCHMARK.md#testing-four-query-prefill) to measure the tradeoff on your device.

**Synthetic measurements.** Chromium 156 on Linux with two CPUs and SwiftShader software WebGPU, compared with [af5752a](https://github.com/BxMattOG/DS4Web/commit/af5752a924cb2b47930d692c942e9e92de3dabb2). Both tables give warm median milliseconds (minimum–maximum) with balanced order, after one initial and one warm-up pass per setting. Negative changes indicate lower latency. These measurements do not establish throughput on a physical GPU.

The isolated test used deterministic FP32 inputs already on the GPU, 16 query heads, sliding width 256 with eight KV heads or global width 512 with one KV head. It timed one layer including result mapping and copy. Paged cases return unnormalized summaries before the host merge.

| Attention only | Baseline ms | Four queries ms | Change | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| Sliding, first 96 | 2,376.6 (2,231.6–2,623.5) | 1,097.7 (1,029.4–1,217.6) | -53.8% | 4/4 |
| Global, first 96 | 2,695.1 (2,568.6–2,882.2) | 1,220.6 (1,086.5–1,570.2) | -54.7% | 4/4 |
| Sliding, final 16 of 228 | 1,330.5 (1,285.3–1,390.4) | 461.6 (436.1–478.8) | -65.3% | 4/4 |
| Global, final 16 of 228 | 1,556.2 (1,499.7–1,612.9) | 604.4 (577.6–632.0) | -61.2% | 4/4 |
| Sliding, 9 across ring wrap | 3,155.5 (3,002.2–3,731.4) | 1,385.2 (1,304.6–1,481.3) | -56.1% | 4/4 |
| Sliding, 13 across page boundary | 722.1 (693.6–822.6) | 375.2 (344.6–394.5) | -48.0% | 4/4 |
| Global, 13 across page boundary | 876.0 (807.9–945.3) | 477.5 (464.0–535.3) | -45.5% | 4/4 |

The generation test used the two-layer [synthetic GGUF](../gemma4-fixture.js), 32-wide embeddings, 64-wide FFN, Q4_0 projections, a tied Q8_0 head and a warm 4 MiB RAM cache. GPU weight limits were 6 KiB for one cached layer, 4 MiB for full residency or zero for paged. Both variants used a 512-byte tile limit and 1 KiB stream windows. The 76-token opening and 228-token follow-up with 72 reused tokens use the [same ID construction as wide prefill](#experimental-wide-prefill). The partial runs generated 12 tokens, the other cases eight. All used FP32 KV except the FP16 check. No measured turn read projection weights from the file.

| Prefill in synthetic generation | Baseline ms | Four queries ms | Change | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| Partial, 76 tokens | 642.6 (585.7–685.2) | 580.1 (559.9–784.1) | -9.7% | 3/4 |
| Partial, 228 tokens | 2,581.7 (2,444.2–2,665.7) | 1,408.5 (1,339.5–1,470.8) | -45.4% | 4/4 |
| Full, 76 tokens | 778.9 (733.6–929.1) | 594.0 (505.7–681.5) | -23.7% | 4/4 |
| Full, 228 tokens | 2,674.1 (2,541.1–2,849.3) | 1,460.5 (1,351.6–1,523.8) | -45.4% | 4/4 |
| Paged, 193 tokens | 2,327.9 (2,244.4–2,541.0) | 1,803.8 (1,754.6–1,897.0) | -22.5% | 4/4 |
| Partial, FP16 + paged fusion, 130 tokens | 1,610.7 (1,522.0–1,699.3) | 1,713.8 (1,118.1–2,309.6) | +6.4% | 1/2 |
| FP16 + fusion repeat, 130 tokens | 1,481.4 (1,373.3–1,680.8) | 1,161.3 (1,037.0–1,327.7) | -21.6% | 4/4 |

**First use and variability.** The first 76-token prefill rose from 2.05 to 3.36 seconds with partial residency and from 1.42 to 3.53 seconds with full residency. The subsequent first 228-token turn fell from 3.82 to 1.69 seconds and from 3.34 to 1.52 seconds respectively. Each cold result is one observation in fixed order with on-demand shader setup and initially empty weight caches. It cannot isolate compilation cost. The UI benchmark warms the weights before the experimental variant runs.

The warm FP32 follow-up saved about 45% of prefill time with both cache sizes. Steady decode time on that turn changed by −2.0% with partial caching and +3.2% with full caching. The decode shaders are unchanged. A 131-token negative control with the option off recorded 1,514.2 ms on the baseline and 1,615.6 ms on the candidate (+6.7%, two warm pairs), despite identical dispatch counts and transfer sizes. A separate 33-token UI check was slower with the option enabled in one run. Small samples and software rendering limit the conclusions. With FP16 KV and paged fusion, the initial two warm pairs showed a 6.4% increase in median prefill time, including a large spike that also affected decode. A separate four-pair repeat showed a 21.6% decrease. Both runs appear in the table.

All measured greedy IDs, prompt logits, observed vocabulary rows, prompt hidden states and live KV matched the baseline within each precision. The isolated FP32 tests matched exactly, as did checks with packed KV, uneven query counts, dissimilar masks and a 192-row batch. The [browser self-test](../gemma4-probe.js) exercises masked pages and partial residency. Test with the target GGUF on each GPU before considering a default change.

### 7. Further prefill work

- Measure whether compiling [fused prefill pipelines](../flash-kernels.js) during the first weight loads can lower the first warm latency. Compare cold, first warm and later prompts separately. Skip compilation when the cache cannot hold a complete attention block.
- Compare gathering embeddings from a fully resident tied output head against the batched file reader.
- Measure whether caching complete **projection plans** saves additional work beyond the shared scales and projection tables. Invalidate bindings when a pooled buffer or weight changes.
- Compare the four-query kernel with smaller tiles on adapters limited by workgroup memory. Measure first-use setup and warm prefill separately. Investigate sharing KV across grouped query heads in decode.

## Autoregressive decode

### Paged baseline

With the default settings, one ordinary text step on the [host-coordinated decoder](../gemma4-layer.js) maps grouped QKV, one or more attention results, the output projection and the gated feed-forward result for each layer. It then maps the vocabulary head. That is **at least 193 readback mappings per step** for 48 layers under the current implementation. CPU normalization, RoPE, residuals and page merging interleave with these calls. The [vector dispatcher](../gpu-dispatch.js) also allocates and retires buffers per call.

Even with some weights cached, [paged attention](../gemma4-attention.js) packs and uploads the visible history to answer the next query. At a 4,096-token visible context that payload is about 768 MiB across layers per step, in addition to the weight traffic. Page batching limits each individual allocation. It does not remove the repeated transfers.

### Experimental paged layer fusion

**Off by default.** Choose **Settings → Model-specific options → Fuse paged Gemma layers** for a text turn without an MTP assistant. Try [the paired benchmark](BENCHMARK.md#choosing-an-experiment) first. Use the same switch setting to reuse an in-memory or disk KV prefix. The default disk format is unchanged. The experimental mode marks its checkpoints separately because moving RMS normalization to the GPU can change rounding and generated text.

After paged attention, the [decoder](../gemma4-layer.js) normally reads the output projection back to the CPU, adds the normalized result to the layer input, normalizes again and uploads the FFN input. With fusion, [the projection loop](../flash-kernels.js) appends the two normalization dispatches to the last attention output tile. It keeps the residual on the GPU through gate, up and down, applies the final normalization, residual and scale on the last down tile, then maps the finished layer once. Weights can still stream from RAM or the GGUF. The weight budget and number of projection dispatches are unchanged.

- The four matrices must use Q4_0 or Q8_0. Fully resident steps and existing fused prefill passes take precedence. Diagnostics counts successful paged fusions across prefill and decode. A fully cached model can use the experiment on its first load before the cache fills.
- Unsupported layers keep the host path. On a recoverable WebGPU allocation failure the engine retires the scratch pool, disables fusion on those kernels and retries from the current attention result. It never appends the layer's KV twice. Cancellation, validation errors and failed reads propagate.
- Each eligible layer saves one readback per batch or decode step. With one attention mapping per layer, the 48-layer lower bound moves from 193 to 145 for fully paged decode and from 130 to 98 for 16 resident layers. More attention pages can still require extra mappings. At a 2 GiB weight budget the uniform Q4_0 model still needs at least 4.24 GiB of weight traffic per ordinary step from outside the GPU cache.

#### Paired measurements

Compared with [f145ec7](https://github.com/BxMattOG/DS4Web/tree/f145ec7) on Chromium 156, Linux, **SwiftShader**. The [trace](../gemma4-reuse-trace.js) alternated the order of the two builds on one device with separate weight caches. Each case excluded a cold pair and a warm-up pair. All prompts were recomputed. Times are medians, with decode measured from the second token to the last. The fixtures use reduced matrix widths. Only the 48-layer fixture has the full attention schedule. All rows use FP32 KV except the FP16 check.

| Layers / GPU weight cache | Prompt / output tokens | Warm pairs | Prefill ms | Steady ms/token | Mappings/step |
| --- | ---: | ---: | ---: | ---: | ---: |
| 48 / 16 resident layers | 27 / 3 | 3 | 5,246.70 → 5,172.10 | 757.10 → 694.30 | 130 → 98 |
| 2 / paged | 27 / 9 | 12 | 205.95 → 218.25 | 74.72 → 72.95 | 9 → 7 |
| 2 / one resident | 27 / 9 | 12 | 242.45 → 240.75 | 53.58 → 53.50 | 6 → 5 |
| 2 / both resident | 27 / 9 | 6 | 282.15 → 307.25 | 28.07 → 28.13 | 1 → 1 |
| 2 / one resident, FP16 | 27 / 9 | 4 | 232.45 → 257.40 | 58.30 → 65.65 | 6 → 5 |
| 2 / one resident | 153 / 5 | 4 | 1,692.00 → 1,669.35 | 65.90 → 67.50 | 6 → 5 |

All 335 greedy IDs matched. Across 287 vocabulary rows returned to the host, maximum absolute logit difference was 1.05 × 10⁻⁷ or less. All warm pairs matched in weight traffic. The 48-layer case saved 32 mappings and 4,096 readback bytes per step with the same 253 submissions. Its 8.3% lower median decode latency covers just three single-step samples per build. The two-layer cases show substantial timing variation, including slower prefill on the fully resident control where neither warm path used paged fusion.

The [12B projection test](BENCHMARK.md#full-size-projection-tests) used the actual sliding output and FFN matrix dimensions, streamed Q4_0 weights from RAM and compared every output against the warmed default. Both versions streamed 108,380,160 bytes and submitted seven times per call. Mappings dropped from two to one. The fused block uploaded 46,112 additional bytes for scales and parameters.

| Rows | Warm pairs | Median ms per block | Maximum absolute difference |
| ---: | ---: | ---: | ---: |
| 1 | 6 | 2,700.15 → 2,779.60 | 9.54 × 10⁻⁷ |
| 8 | 3 | 8,354.50 → 8,359.00 | 1.44 × 10⁻⁶ |

**Fewer readbacks did not consistently improve speed.** Measure warm prefill, steady throughput and first-token latency on the target hardware before enabling this in chat.

To repeat the 48-layer comparison on an idle app page, run the following in DevTools. Omitting `control` compares the two paths in the current build. To compare checkouts instead, supply the baseline's `createFlashKernels` and `generateGemma` as `control` using the [two-checkout instructions](#reproduce-the-comparison).

```js
const { traceGemmaReuse } = await import("./gemma4-reuse-trace.js")
const report = await traceGemmaReuse({ fusion: true, fullDepth: true, gpuLimit: 84672,
    maxTokens: 3, runs: 3, tileBytes: 4194304, windowBytes: 16777216 })
console.table(report.trials.filter(t => t.stage === "warm").map(t =>
    [t.version, t.prefillMs, t.stepMs, t.decode.maps, t.maxDiff]))
```

### Reusing paged projection buffers

During ordinary Gemma decode, [the projection cache](../gemma4-projection-cache.js) reuses the input, output, intermediate, readback and uniform buffers for matching Q4_0 and Q8_0 projections. This covers the paged suffix after a GPU-resident prefix, including a paged output head. Prefill, the first output head, assistant verification and fully resident steps keep their existing allocation paths.

- One projection at a time borrows the buffers until the final readback has been copied and unmapped. Inputs are rewritten on every call. Only fixed shape and tile tables skip upload.
- The weight cache still selects each tile. Streamed weights still upload on each use. A bind group can be reused only with the same projection layout, pipeline, weight buffer and byte range. The existing two staging buffers now grow as needed across projections, each up to 16 MiB.
- The cache retains up to 16 layouts and 8 MiB of idle buffers outside the weight budget, plus those staging buffers. Unpacked projections, plans with over 512 tiles per matrix and overlapping calls use temporary buffers. The pool is released on completion, cancellation or failure. A memory error retries without the pool before reducing streaming or dropping GPU weights.

#### Synthetic comparison

The [paired trace](../gemma4-reuse-trace.js) compared [8480b1a](https://github.com/BxMattOG/DS4Web/tree/8480b1a) with reuse on Linux in Chromium 156 using **SwiftShader**, a software adapter. Each mode used one device, separate weight caches, one cold pair and one warm-up pair. The following medians cover 16 warm pairs in alternating order. The two-layer fixture used FP32 KV, 27 prompt tokens, nine greedy outputs, a fresh prompt cache, 512-byte weight tiles and 1 KiB staging windows. The GPU weight budgets were 0, 6 KiB and 4 MiB. Steady time per token covers outputs three through nine. Prefill ends before the first vocabulary projection.

| Mode | Prefill ms | First token ms | Steady ms/token | Buffers over 7 steps | Bind groups over 7 steps | Submissions over 7 steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Paged | 242.15 → 243.80 | 267.45 → 271.80 | 84.91 → 84.66 | 539 → 70 | 406 → 20 | 252 → 252 |
| One resident layer | 248.25 → 266.00 | 275.55 → 286.80 | 58.77 → 58.71 | 280 → 35 | 294 → 7 | 189 → 189 |
| Fully resident | 324.00 → 299.00 | 341.25 → 308.10 | 35.01 → 33.06 | 0 → 0 | 4 → 4 | 7 → 7 |

**The clear gain is fewer allocations.** Median paged and partial decode times were within 0.3% of the control. Reuse won 8 of 16 paged pairs and 11 of 16 partial pairs. Partial prefill took 7.1% longer in this sample. Prefill and fully resident steps never borrow these buffers and had identical resource counts, so the timing variation on those paths warrants caution. An earlier prototype also pooled prefill buffers. Two independent browser pairs showed higher median prefill latency at both smaller budgets, so prefill reuse was left out.

A separate four-pair check with FP16 KV on the partially resident path measured 58.19 → 59.80 ms/token. Across the 52 measured pairs with both KV formats, all 468 greedy IDs and all 340 host logit rows of 373 values matched between builds. Fully resident steps return only token IDs after the first row. The count of submissions, weight traffic from each source and bytes streamed were unchanged. The paged and partial fixtures still streamed 215,226 and 160,146 bytes respectively per warm generation. No warm run read projection tiles from the file.

The [standalone FFN trace](../gemma4-ffn-trace.js) used production Q4_0 dimensions of 3,840 × 15,360 and one input row. Eight alternating warm pairs measured **2,938.75 → 2,652.45 ms per block** (9.7% lower median, faster in six pairs). Both paths streamed 99,532,800 bytes from RAM and submitted six times per call. New storage buffer allocations dropped from 33,646,592 bytes to zero per warm call. The same buffers remain live across calls, so this measures allocation volume. Peak GPU memory was not measured. At 512 hidden units the medians were 167.75 → 159.05 ms, faster in four of eight pairs. All 3,840 output values matched on each call in both tests. These block measurements cannot predict token throughput on Intel or NVIDIA hardware.

To reproduce, use the [two-checkout instructions](#reproduce-the-comparison) with `8480b1a` as the baseline. Run this on the idle candidate page.

```js
const { createFlashKernels } = await import("../baseline/flash-kernels.js")
const { generateGemma } = await import("../baseline/gemma4-engine.js")
const { traceGemmaReuse } = await import("./gemma4-reuse-trace.js")
const { traceGemmaFfn } = await import("./gemma4-ffn-trace.js")
for (const gpuLimit of [0, 6144, 4194304]) {
    const report = await traceGemmaReuse({ control: { createFlashKernels, generateGemma }, gpuLimit, runs: 16 })
    console.table(report.trials.filter(t => t.stage === "warm"))
}
console.table(await traceGemmaFfn({ control: createFlashKernels, reuse: true, streamed: true,
    fullSize: true, batches: [1], runs: 8 }))
```

### GPU KV handoff

For text replies with at least two requested tokens and no assistant, the [resident decoder](../gemma4-resident.js) can take ownership of buffers produced by [fused prefill](../gemma4-prefill.js). Even a single fused batch qualifies. This can eliminate the prompt KV upload between the first two tokens. It leaves the host mirror, weight transfers and per-step KV readback in place.

- **Sliding layers** use the same physical slot for an absolute position in both phases. The ring may include extra rows to cover prefill overlap. Decode still attends to at most one window. The planner keeps a ring only when the extra space fits alongside the full planned decode capacity within 1 GiB.
- **Global layers** bind aligned byte ranges of the prefill buffer as pages of up to 512 rows. Decode adds new pages as needed. Neither path needs a GPU copy to transfer ownership.
- **Fallback** uses the matching host history. A final unfused batch of one to seven rows needs only its missing rows uploaded for a compatible layer. An exact prefix hit with no new prefill, incompatible buffers and retries after memory pressure can require a full host upload. Unselected buffers are freed when residency is decided. Early EOS, cancellation and errors release any remaining buffers.

#### Measured decode startup transfers

The [trace](../gemma4-trace.js) compares a warm run with a control that discards GPU KV after the same fused prefill. Both process 73 prompt tokens on SwiftShader with reduced-width matrices. The two-layer cases emit eight tokens and the 48-layer case emits three. Greedy token IDs, prefill and initial head write bytes, decode submissions and readback counts matched within each pair.

| Resident layers and output head | GPU weight cache | Prompt KV uploaded from host, control → handoff | All decode `writeBuffer` bytes, control → handoff | Decode submits / maps |
| --- | ---: | ---: | ---: | ---: |
| 1 of 2, paged head | 6 KiB | 1,024 → 0 | 86,984 → 85,960 | 63 / 42 |
| 2 of 2, paged head | 12 KiB | 10,368 → 0 | 13,952 → 3,584 | 14 / 14 |
| 2 of 2, resident head | 4 MiB | 10,368 → 0 | 11,264 → 896 | 7 / 7 |
| 16 of 48, paged head | 84,672 B | 33,024 → 0 | 331,584 → 298,560 | 506 / 260 |

The reduction in `queue.writeBuffer` payloads matches the reported KV reuse exactly. These counts exclude mapped weight staging. They measure requested uploads, and hardware timing remains unverified. To reproduce, run the following from the idle app’s developer console.

```js
const { traceGemma } = await import("./gemma4-trace.js")
console.log(await traceGemma({ compareHandoff: true }))
console.log(await traceGemma({ compareHandoff: true, fullDepth: true }))
```

The [Gemma self-test](../gemma4-probe.js) restores 510 rows, fuses 13 more, then evaluates one row outside fusion. The decoder uploaded just that last row per layer. Over the next three steps the maximum absolute error against scalar logits and new KV was 7.15e-7. Separate tests with a 1,024-row sliding window crossed ring growth, global page growth and wrap boundaries. Six decode steps matched the host-upload control exactly for prompts ending at 126, 510, 1,094 and 1,222 rows.

**12B estimate at 4,096 tokens.** If the first 16 layers have compatible prefill buffers, decode can avoid uploading `14 × 1,024 × 16 KiB + 2 × 4,096 × 4 KiB = 256 MiB` once per reply. For all 48 layers the corresponding estimate is 768 MiB. Short tails, partial fusion and memory pressure reduce the savings. For example, the [12B shape test](../gemma4-prefill.test.mjs) reserves all 12,288 decode slots in the 1 GiB plan. With no space left for sliding overlap, the eight global layers can still reuse 128 MiB at a 4,096-token prompt. To measure latency on hardware, compare with [the version before handoff](https://github.com/BxMattOG/DS4Web/tree/9f68934) at the same cache budget and record the second-token gap and peak memory.

### Reusing GPU setup across replies

The first generated token comes from the prompt’s final hidden row. The next one must wait for the [resident decoder](../gemma4-resident.js) to initialize. Previously, even a warm worker requested new compute pipelines and uploaded the same per-layer constants here. [Gemma setup](../gemma4-setup.js) now shares work across fused prefill and both resident decode paths.

- Each GPU device keeps its own shader modules and pipeline promises, keyed by shader, entry point and specialization constants. Concurrent requests share a build. A failed build can be retried. The first use of a different path, such as tiled attention, can still compile new pipelines.
- With GPU weight caching enabled, the loaded kernels can retain up to **4 MiB** and **1,024 buffers** outside the weight and KV budgets. The 12B norm scales and token suppression mask alone use about 3 MiB. The cache matches vectors, Q/K scales and masks by owner, uniforms by exact bits and projection tables by geometry. Overflow uses temporary buffers.
- Bind groups, positions, rotary phases, activations, readback buffers and GPU KV remain local to the reply. A smaller GPU weight budget clears retained parameters at a safe boundary. A failed initialization drops suspect parameters. A GPU memory error in this path disables retention for the remaining lifetime of those kernels. A new device starts cold.

#### Warm setup measurements

The [setup trace](../gemma4-setup-trace.js) ran on [ea56469](https://github.com/BxMattOG/DS4Web/tree/ea56469) and [1397470](https://github.com/BxMattOG/DS4Web/tree/1397470) in Chromium 156 on Linux with SwiftShader and portable kernels. Each GPU budget started with a fresh device. One cold generation preceded two warm generations. Every generation recomputed the prompt without prefix reuse and emitted three greedy tokens. The two-layer fixture used 73 prompt tokens and the 48-layer fixture used 27. Both have reduced matrix widths. All 24 runs matched the token IDs for their fixture. Bind group and queue submission counts matched across revisions.

| Resident layers | GPU weight budget | Pipeline requests | Buffer allocations | Setup writes | Setup bytes written |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 of 2 | 6 KiB | 4 → 0 | 30 → 14 | 16 → 0 | 4,224 → 0 |
| 2 of 2 and head | 4 MiB | 6 → 0 | 51 → 18 | 33 → 0 | 8,672 → 0 |
| 16 of 48 | 84,672 B | 4 → 0 | 253 → 14 | 239 → 0 | 66,448 → 0 |
| 48 of 48 and head | 4 MiB | 6 → 0 | 734 → 18 | 716 → 0 | 199,104 → 0 |

Counts cover one warm initialization with compatible GPU KV handed off from prefill. Shader module creations also dropped from two to zero in each case. With an exact prefix hit or incompatible KV, the decoder may still need to upload history. In the last warm 48-layer run, prefill and initial scoring together also wrote fewer bytes through `queue.writeBuffer`, from 378,832 to 338,800 with 16 resident layers and from 211,344 to 91,664 with all layers resident.

| Resident layers | Mean warm setup, ms | Mean first-to-second-token gap, ms |
| --- | ---: | ---: |
| 1 of 2 | 455.50 → 2.15 | 525.45 → 54.80 |
| 2 of 2 and head | 737.10 → 2.75 | 764.35 → 30.65 |
| 16 of 48 | 515.55 → 4.30 | 1,565.45 → 1,007.60 |
| 48 of 48 and head | 832.40 → 12.30 | 1,387.70 → 514.85 |

These wall times average just two warm replies per case on a **software adapter**. They illustrate the cost of repeating setup in this environment. Real 12B latency and steady-state throughput still need measurement on physical GPUs. The gap includes the first decode step, which still processes uncached layers and the head in partial mode.

To reproduce, start the app and run the following in the idle page’s developer console. Use `1397470` for the setup change in isolation. For the baseline, copy only `gemma4-setup-trace.js` into a clean checkout of `ea56469` and repeat in a fresh page.

```js
const { traceGemmaSetup } = await import("./gemma4-setup-trace.js")
console.log(await traceGemmaSetup())
console.log(await traceGemmaSetup({ fullDepth: true }))
```

### Partially resident path

After the first token, [the planner](../gemma4-resident.js) starts at layer zero and stops at the first missing tile, unsupported projection format or capacity limit. It checks the weight cache without loading extra weights. Each included layer must have all its Q4_0 or Q8_0 projections cached and space for the next KV row. If the first layer is incomplete, the entire step uses paged WebGPU. Later cached tiles still help individual projections.

1. Take the selected sliding rings and global pages from prefill when possible. Upload any missing history from the host and keep the buffers on the GPU for the reply.
2. Embed the token on the host. Recheck the cached tiles immediately before submission. Run the selected layers in groups of up to eight per submission, keeping intermediate activations on the GPU.
3. Map one buffer containing the last selected layer's residual and each selected layer's newest KV row. Mirror the rows on the host so the existing decoder can resume. Run the remaining layers, final normalization and output head on the paged path. If all layers fit, only normalization and the head remain.
4. Commit after scoring. On eviction or KV exhaustion, continue with paged execution. On a recoverable GPU allocation failure, discard any uncommitted rows, release resident state and retry the current input without sampling or emitting it again. Cancellation and validation errors propagate.

For `n` resident layers and a paged head, the lower bound is `1 + 4 × (48 − n) + 1` mappings per step. The first mapping crosses the layer boundary and the last reads the head. Longer histories can require more attention mappings. Fully resident decoding has its own output path.

**12B example, calculated from tensor shapes.** At 2 GiB, 16 fully cached Q4_0 layers would reduce the lower bound from 193 to 130 mappings. Those layers comprise 14 sliding and two global layers. At 4,096 visible tokens that is 256 MiB of KV that can stay on device between steps. Each step reads back 232 KiB of new KV plus a 15 KiB residual for this prefix. The host still stores all layers' histories. Pipeline setup, uncached weights and any remaining initial uploads can dominate short replies.

To isolate this change, compare with [the previous version](https://github.com/BxMattOG/DS4Web/tree/ac3b41a) using the same model, prompt, device and weight cache budget. Check the actual layer and step counts in Diagnostics. Disabling the weight cache changes both synchronization and weight transfers.

### Fully resident path

Full residency in [`createGemmaResident`](../gemma4-resident.js) requires Q4_0 or Q8_0 for every projection and the output head, a complete set of GPU weight tiles, compatible device limits and space for the next KV row. Media and assistant turns bypass both resident decode modes. A tied head permits on-device embedding. The [worker](../probe-worker.js) requests subgroups only for a fixed 32-lane adapter with the required feature and WGSL support.

- **Resident initialization** follows the first emitted token. Even with [warm pipelines and parameters](#reusing-gpu-setup-across-replies), the engine still checks residency, allocates mutable state, creates bind groups and reuses or seeds KV. Profile this work separately from the first decode step. Any reuse of bind groups must account for eviction and changes to KV, scratch and weight buffers.
- To maintain the **host KV mirror**, each step submits six eight-layer groups, copies the new KV for all 48 layers and maps a combined result. Compact greedy selection reduces a 1 MiB logits row to 4 KiB of candidates, but still returns 672 KiB of FP32 KV or 336 KiB of FP16 KV. Greedy pairing can reduce the score component to 16 bytes per step and share a mapping across two steps. The KV copy remains. Test asynchronous double-buffered host snapshots with bounded lag. Never release the only valid copy of a dirty page. Require eviction, wrap, cancellation and rejected-pair tests before delaying a commit.
- **Submission overhead** includes scanning the resident tile map and encoding the layer passes again at each step. Test fewer submits per token and a cache generation counter to avoid rebuilding tile lists when unchanged. Preserve synchronous validation before submission, cooperative cancellation and watchdog headroom on slower devices.
- The **resident attention** path already splits longer histories into 32-row tiles and merges the summaries on device. Compare [decode thresholds](#resident-decode-attention-threshold) at the same context positions before tuning tile width. The portable [attention shader](../gemma4-attention.wgsl) performs a barrier-based reduction for each key. A subgroup variant should retain the portable fallback and compare logits around ring wrap and global page transitions.
- For **sampling** at positive temperatures, full logits return to the CPU for softcapping, probability mass and sorting in [`sampleFlashToken`](../flash-engine.js). The initial output head also returns full logits at temperature zero. First reuse compact greedy selection for that head. Then profile sampled output. A GPU shortlist needs exact mass accounting and a full-row fallback whenever top-p, min-p, suppression or rounded ties could change the winner. Compare seeded samples and random draw counts.

### Experimental Fixed Q4 FFN decode

The [dedicated benchmark](BENCHMARK.md#testing-fixed-q4-ffn-decode) tests how much the resident FFN down projection can gain while keeping the original GGUF layout. The [portable](../gemma4-paired.wgsl) and [32-lane subgroup](../gemma4-paired-subgroup.wgsl) shaders specialize the Q4_0 block count at pipeline creation. Each 128-thread workgroup computes four output rows. Four lanes share each 18-byte block and read the payload across word boundaries when necessary. The decoder uses the same cached tiles for both variants, even when only a prefix of layers fits on the GPU. No extra weight buffers or packing pass are needed.

**Earlier hardware evidence.** A standalone synthetic FFN test on AMD Strix Halo used the portable path and four rotating down buffers. Over 26 balanced rounds, median FFN time fell from 917.5 to 852.0 µs (−7.1%) and down projection time from 311.3 to 237.6 µs (−23.7%). The down and residual outputs matched exactly. This test covered one FFN block. The effect on full-model generation remains unmeasured.

**Integrated shader checks.** Chromium 156 on Linux with SwiftShader ran the portable shader on a 15,360 → 3,840 down projection using the same two resident weight tiles (33,177,600 bytes total). Each of two runs used two warm-ups and 12 timed pairs in alternating order. Median wall time from encoding through readback fell from 644.05 to 373.80 ms (−42.0%) and from 654.75 to 373.35 ms (−43.0%). Fixed Q4 was faster in all 24 pairs. All 92,160 measured values matched exactly across the two runs with the same input sequence. The subgroup pipeline compiled here. Execution on a 32-lane adapter still needs validation.

On the two-layer fixture, all 22 down tiles reused the original GPU buffers. Across FP32 and FP16 KV checks, 40 single steps matched exactly for logits and appended KV rows, and all 32 paired greedy decisions matched, including across sliding-window wrap.

**Steady decode on the synthetic fixture.** Each unprofiled FP32 KV sweep used four measured rounds. Full residency used a 28-token opening and a 48-token follow-up with 16 reused tokens, generating 16 tokens per turn. Partial residency used one cached layer, a 12-token opening and 12 outputs. The repeat included a new first-layer budget check before timing.

| SwiftShader workload | Initial tok/s, default → Fixed Q4 | Repeat tok/s, default → Fixed Q4 |
| --- | ---: | ---: |
| Full, opening | 11.62 → 11.86 (+2.0%) | 11.04 → 10.01 (−9.3%) |
| Full, follow-up | 11.75 → 12.26 (+4.4%) | 10.58 → 11.31 (+6.8%) |
| Partial, opening | 10.85 → 11.73 (+8.1%) | 10.08 → 9.81 (−2.7%) |

All 704 measured greedy IDs matched the reference. Peak live buffer bytes were identical between variants for each workload. Both opening results reversed on repeat. The fixture splits 32 output rows across 11 dispatches to test uneven tiles. Gemma 4 12B normally splits 3,840 rows across two dispatches at a 16 MiB tile limit. Use full-model measurements on the target GPU before choosing a default.

### Experimental paired FFN scales

The [dedicated comparison](BENCHMARK.md#testing-paired-ffn-scales) tests a different read pattern for the resident Q4_0 down projection. A GGUF block stores a two-byte half scale followed by 16 payload bytes. This puts half the payloads between word boundaries. The [GPU packing pass](../gemma4-paired.wgsl) moves the scales to the front of each row and aligns the payloads. In groups of 16 blocks, it stores the scales for blocks `b` and `b + 8` in a single word. Each lane can load both scales at once and accumulate two successive blocks in the original order. Both the portable and [32-lane subgroup](../gemma4-paired-subgroup.wgsl) shaders handle four rows per workgroup, including partial last groups.

The 12B down projection has 3,840 rows of 480 blocks, or 33,177,600 bytes per layer. The layout preserves the encoded values and size. Keeping a second copy for 48 layers costs 1,592,524,800 bytes. The [benchmark worker](../gemma4-paired.js) reserves this within the chosen GPU weight limit, packs up to four layers per submission, waits for completion and checks cancellation. It releases the extra buffers when the run finishes or fails. This avoids changing any cached GGUF tile shared with prefill.

**Earlier hardware evidence.** A standalone synthetic FFN test on AMD Strix Halo used the portable path and four rotating down buffers. Over 26 balanced rounds the median FFN time fell from 917.5 to 770.0 µs and the down operation from 311.3 to 163.8 µs. That probe repacked on the CPU outside the timed interval. The paired shader also changes workgroup geometry and specializes the Q4_0 loop, so the timings cannot isolate the contribution of the paired scale load alone.

**Integrated shader checks.** Chromium 156 on Linux with SwiftShader ran the full-width 15,360 → 3,840 down operation. Every repacked byte matched an independent CPU implementation. Across ten alternating timed pairs after two warm-ups, all 38,400 output values matched exactly. Median wall time from encoding through readback was 599.60 ms for the default and 241.05 ms for paired scales. The subgroup pipeline compiled on this adapter. Execution used the portable path.

On the two-layer fixture, 40 single steps and 32 paired greedy decisions with FP32 and FP16 KV matched across decoders, including sliding-window wrap. Single-step logits and appended KV rows had zero maximum absolute difference. These software tests verify the implementation. A full-size GGUF run on each target GPU is needed to evaluate end-to-end performance and setup cost.

Two unprofiled runs used a 28-token opening, a 48-token follow-up with 16 reused tokens, 16 outputs per turn and four measured rounds. All 256 measured output IDs matched per run. The first run preceded a correction to the reported per-tile padding. Both used the same shaders and fully resident fixture. Steady throughput varied enough to reverse the result.

| SwiftShader run | Opening tok/s, default → paired | Follow-up tok/s, default → paired |
| --- | ---: | ---: |
| Initial | 13.29 → 13.54 (+1.8%) | 12.47 → 13.57 (+8.7%) |
| Repeat | 11.55 → 10.79 (−6.5%) | 11.43 → 10.56 (−7.6%) |

The reduced model has only 32 output rows per down matrix, split into 11 small dispatches to exercise uneven tiles. Gemma 4 12B normally uses two dispatches for 3,840 rows with a 16 MiB tile limit. The reduced model cannot predict the full model's speedup.

### Resident decode attention threshold

With one KV page, [resident attention](../gemma4-resident.js) now switches from direct attention to parallel 32-row tiles at zero-based position **32**. Adapters explicitly marked as fallback by WebGPU keep **128**. The [threshold sweep](BENCHMARK.md#testing-decode-attention-thresholds) still tests 32, 64, 96 and 128. Scratch space, page alignment, workgroup limits and multi-page handling retain their existing checks. This affects the resident layers of full and partial decode. A prompt starting at 128 or later takes the same path under either cutoff.

#### Hardware measurements

The following full-model runs compared the previous 128 cutoff with 32 in Edge 159 with GPU profiling. Both used fully resident Gemma 4 12B Q4_0 weights, FP32 KV, the same prompt IDs, a 52-token opening and a 96-token follow-up with 48 reused tokens. Each turn generated 100 tokens. The rates are steady medians. Decode time adds the two first-to-last-token intervals per round before taking the median.

| Adapter | Measured rounds | Opening tok/s, 128 → 32 | Follow-up tok/s, 128 → 32 | Decode time, 128 → 32 |
| --- | ---: | ---: | ---: | ---: |
| AMD Strix Halo, portable | 5 | 10.54 → 11.89 | 11.04 → 11.83 | 18.37 → 16.74 s |
| NVIDIA Blackwell, subgroups | 3 | 14.45 → 17.84 | 15.77 → 17.79 | 13.30 → 11.30 s |

The earlier setting improved steady throughput on both turns in every paired round. On AMD, opening attention and KV time at positions 96–127 fell from 30.69 to 9.68 ms per step. At 128–150 both paths used tiles and took 9.73 and 9.76 ms. Only positions 52–63 distinguished 32 from 64 on these prompts. Shorter positions, other adapters and partial residency need separate hardware measurements. Generated IDs matched the warm reference for each turn. The model benchmark compares logits at the end of prefill, before the first decode step.

#### Software checks

On Chromium 156 with SwiftShader, the isolated FP32 tiled path took longer in **16 of 18** comparisons between positions 32 and 127. The median change across the 18 latency ratios was **+12.3%**. Each trial timed one layer from command encoding through readback with the same generated input already on the GPU. The two shapes used 16 query heads, eight KV heads at width 256 for sliding attention and one KV head at width 512 for global attention. These are medians of eight trials per path after two warm-ups, alternating order.

| Position | Sliding direct ms | Sliding tiled ms | Global direct ms | Global tiled ms |
| ---: | ---: | ---: | ---: | ---: |
| 52 | 19.20 | 22.95 | 22.65 | 25.80 |
| 96 | 36.95 | 39.15 | 41.20 | 45.10 |
| 127 | 42.05 | 46.45 | 49.25 | 56.65 |

A separate **Synthetic · full** test used the portable decoder, two layers, an eight-row sliding window, FP32 KV and profiling off. The prompts contained 52 and 96 tokens with 48 reused on the follow-up. Four measured rounds of 100 outputs per turn gave the following medians.

| Threshold | Opening tok/s | Follow-up tok/s | Opening 96–127 ms/token | Follow-up 97–127 ms/token |
| ---: | ---: | ---: | ---: | ---: |
| 128 (fallback default) | 42.28 | 38.50 | 23.28 | 21.85 |
| 32 | 41.58 | 37.77 | 23.23 | 23.05 |
| 64 | 42.73 | 36.21 | 22.55 | 23.25 |
| 96 | 42.37 | 37.59 | 22.10 | 23.50 |

All 3,200 measured output IDs matched the warm default for their turn. Separate tests with fixed inputs near the four thresholds compared the full decode logits and new KV rows. With FP32 KV, the largest absolute differences were 3.73 × 10⁻⁷ in logits and 1.08 × 10⁻⁶ in KV. The isolated full-width attention outputs differed by at most 1.20 × 10⁻⁷ with FP32 KV and 3.58 × 10⁻⁷ with FP16 KV. Equal greedy choices do not guarantee identical scores.

On the follow-up, all variants used the same tiled path at 128–159, yet the medians in this control range varied by up to 14.3% from the default. These software measurements show no reliable overall gain. A separate short-context check at positions 32, 33, 40, 47, 48 and 51 found tiling slower in 10 of 12 FP32 comparisons on SwiftShader, with a median latency increase of 10.0%. This is why fallback adapters retain the later cutoff. These timings do not predict hardware throughput.

With a 28-token opening and 48-token follow-up, all 896 measured synthetic IDs matched across four rounds of the four cutoffs with profiling off. At 128 and 32 respectively, steady rates were 46.54 and 45.45 tok/s on opening and 49.13 and 45.36 tok/s on follow-up. Separate single-step and paired greedy checks for 32 versus 128 started at positions 31, 47, 51, 63, 95 and 127 and included a 65-row sliding window. The maximum absolute differences were 5.78 × 10⁻⁷ in single-step logits and 2.27 × 10⁻⁶ in appended KV rows across both precisions. All 108 predictions matched.

### Draft verification

The optional assistant shares target histories and proposes one token. The target verifies one or two rows and rolls back a rejected proposal. Enabling it excludes resident target decode. Ignoring EOS and final short steps, the approximate cost per committed token is `(draft time + verification time) / (1 + acceptance fraction)`. Compare that value against the fastest ordinary path available on the **same device**. High acceptance can still lose if the target would otherwise remain fully resident. Report accepted proposals, rollbacks and wall time together.

## Startup, reuse and portability

### Compiling WebGPU pipelines on demand

The [kernel factory](../flash-kernels.js) used to wait for the general projection, attention and index scoring pipelines on every new device. Packed Gemma uses its own projection and attention shaders. It now skips all three builds and the general shader file. The separate GeGLU activation for tiled and subgroup paths uses the existing function in [the packed shader](../gemma4-packed.wgsl). Mixed or floating-point models still load the general projection code when needed.

After reading the GGUF directory, the [worker](../probe-worker.js) knows which output head the model needs, including on an exact prompt hit. It starts building that one pipeline while preparing the cache and prompt. The first projection that needs it awaits the same build. [The shader cache](../gpu-dispatch.js) shares in-flight and completed builds on a single device, keyed by shader, entry point and specialization constants. A failure clears that entry so the next request can retry. Profiling callbacks belong to each dispatch and a new device starts cold.

#### Startup measurements

The [startup trace](../gemma4-startup-trace.js) compared [006fff5](https://github.com/BxMattOG/DS4Web/tree/006fff5) with lazy compilation in Chromium 156.0.8078.79 on Linux using SwiftShader. Each version of each pair used a fresh browser process, profile and GPU device. Four pairs per cache mode alternated which build ran first. The two-layer fixture used Q4_0 projections, a tied Q8_0 head, FP32 KV, 4 MiB RAM cache, 27 prompt tokens and four greedy output tokens.

Cold time starts before the synthetic model loads and ends at the first token. It includes kernel setup, prefill, first-use compilation and output scoring. It excludes JavaScript imports, device acquisition, fixture creation and UI. Each device ran one separate warm-up because newly cached weights can enable fused prefill, then two warm generations with no prompt reuse. Times are medians and ranges in milliseconds.

| Cache | Cold first token, base | Cold first token, lazy | Change | Warm first token, base | Warm first token, lazy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full · 4 MiB | 1534.5 (1188.8–2537.2) | 805.6 (671.5–837.0) | −47.5% | 282.2 (222.1–317.8) | 272.1 (198.9–305.3) |
| Partial · 6 KiB | 1564.4 (1539.8–1762.2) | 844.9 (784.6–951.8) | −46.0% | 238.7 (204.2–288.7) | 222.2 (210.8–266.4) |
| Paged · 0 B | 1481.8 (1369.5–1618.5) | 840.2 (808.0–1408.7) | −43.3% | 211.7 (179.1–230.2) | 209.2 (180.5–244.8) |

The first QKV call includes the first packed prefill pipeline, weight reads and dispatch. Its cost rose with partial and zero weight residency. The time saved before prefill outweighed that increase. The four-token totals include the initial scoring and any resident setup.

| Cache | Cold first QKV, base | Cold first QKV, lazy | Cold four tokens, base | Cold four tokens, lazy |
| --- | ---: | ---: | ---: | ---: |
| Full · 4 MiB | 300.7 (198.0–380.0) | 280.0 (216.9–305.0) | 2201.6 (1699.8–3362.2) | 1452.2 (1262.9–1689.7) |
| Partial · 6 KiB | 282.3 (264.8–316.6) | 326.1 (264.8–342.4) | 2192.2 (2000.0–2320.9) | 1383.5 (1227.7–1508.7) |
| Paged · 0 B | 253.3 (240.3–282.1) | 308.2 (286.2–437.4) | 1629.5 (1530.7–1755.5) | 1010.1 (986.6–1752.1) |

Across 48 paired generations, all 192 generated IDs, filtered prompt logits and queue submission counts matched between versions. Each cold start skipped one shader module and three pipelines. Full, partial and paged runs built 9, 7 and 3 pipelines respectively through the fourth token. Neither version built any pipelines during the measured warm runs.

Warm first-token ranges overlap in every mode. Time from token one to four varied. The cold paged median rose from 147.7 to 178.0 ms while the warm paged median fell from 166.2 to 150.7 ms. The warm partial median rose from 115.0 to 117.0 ms. These short software runs establish a startup improvement on the fixture. They leave steady decode speed on hardware open.

To reproduce, copy only `gemma4-startup-trace.js` into the base checkout and serve each checkout with `npm start`. Run the following in a fresh browser profile for each version and budget. Use `0`, `6144` or `4194304` bytes for paged, partial or full weight residency.

```js
const { traceGemmaStartup } = await import("./gemma4-startup-trace.js")
const { trials, logits } = await traceGemmaStartup({ gpuLimit: 6144 })
console.table(trials)
```

Compare the two returned logits rows by stage across builds. The first row is cold, the second is the first repeat, and suppressed IDs are `null`. The trace checks later warm rows against the repeat. A physical GPU and a real GGUF are still needed to estimate user-visible startup savings.

### Further work


- For **conversation reuse**, the worker retains the text model, tokenizer, weights and a rewindable prompt prefix. Only the evaluated prompt IDs and final hidden row are saved for matching. New turns can reprocess the prior answer. Track committed generated IDs and a matching hidden row, then reuse only through an exact token match after the [chat template](../gemma4-tokenizer.js) has trimmed text and removed thought channels. Never reuse an unprocessed final token or a rejected draft.
- For [disk KV](#kv-precision-and-disk-checkpoints), measure first-token latency with and without a save. Consider deferring writes using immutable page references and a bounded snapshot budget. Include the cost of retaining sliding pages until the save finishes.
- [The UI](../chat-ui.js) keeps workers warm only for text chat. **API jobs** start a fresh worker, and the [bridge](../gemma4-api-client.js) polls every 600 ms. Measure client time to first content separately from worker time. Consider a warm API-specific worker with explicit release and per-request prefix isolation, plus long polling or streaming for lower delivery latency. Retain the single-job lease, token checks and disconnect cancellation.
- **Media attachments** bypass grouped text prefill, resident decode and warm chat reuse for the whole turn. Try enabling ordinary text batches outside marked media spans. Keep image spans intact for local bidirectional attention. Profile image resizing, CPU patch normalization and sequential frame projection separately.
- For **portability**, select fast paths by a tested combination of feature support, limits and performance. A failure to compile an optional pipeline should retry the portable variant when safe. Add browser coverage for absent WebGPU, denied storage, fallback adapters, cancellation, device loss and memory pressure. Check desktop Chromium, Safari and Firefox and representative mobile devices before widening compatibility claims.

## Measure on your device

1. Record the commit, OS, browser build, adapter label, RAM, GPU memory if known and power mode. Run **Diagnostics → Synthetic self-tests → Run Gemma 4 self-test**. Copy its result before chatting. Running another diagnostic releases the warm worker.
2. Run `npm run inspect -- /path/to/model.gguf` on the same weights. Start with automatic caches, no assistant, no checkpoint, no media, thinking off, temperature 0 and a 128-token reply limit. Use a fixed public prompt and record its actual token count. Try short prompts and about 512, 1,024 and 4,096 tokens as memory permits.
3. For each configuration, record the first run after reload. Then use **New chat** between repeated prompts to keep the weight cache while clearing the in-memory prefix. Separately test a follow-up that shares a prefix. A page reload does not flush the OS file cache. Label disk checkpoint hits independently.
4. Save **Diagnostics** after each run. Try at least five warm runs per case and report the median and range. For tail latency collect enough runs to estimate a percentile reliably. Keep the tab foregrounded and note thermal throttling or early EOS.
5. Change one variable at a time. Compare disabled, automatic and safely sized manual caches, then the assistant, sampling and media individually. Record cache shrinkage, fallback reasons, resident layers and steps, and accepted drafts. An allocation failure is a result worth recording.

| Reading | Interpretation |
| --- | --- |
| Prefill | Newly evaluated rows divided by time from the end of prefix restoration through final prompt features and scratch release. Includes embedding reads, compilation during this phase and transfers. Includes a partial checkpoint write inside a batch when enabled. Excludes tokenizer setup, full-prompt checkpoint writes and the output head. A complete prefix hit skips the rate. |
| Fused prefill KV | Bytes of prior KV reused on the GPU or uploaded from host history for fused batches. Peak retained KV counts live persistent prefill buffers. Paged attention, new rows and the decode phase are excluded. |
| GPU parameter cache | Hits during the reply and the corresponding buffer sizes summed over those hits. The same buffer can count more than once. Retained bytes describe the parameter cache at the end of the reply. |
| Decode startup KV | Live prompt KV bytes reused directly from the GPU and bytes uploaded from host history when initializing resident layers. Counts include successful reinitializations. Subsequent token writes and host readbacks are separate. |
| Worker time to first token | Start of `runGeneration` through the first generated token ID. Includes model setup inside that function, prompt work, any disk verification, initial output head and sampling. Excludes worker startup, device acquisition, main-thread media decoding, UI paint and API transport. |
| Decode | `(generated − 1) / seconds from first to last emitted token ID`. Includes resident startup and draft work between emissions. Excludes final EOS evaluation and cleanup. Requires two output tokens. Paired tokens may arrive together. |
| Second token gap | Time from the first to second token ID. A large gap with a fast later stream warrants checking resident setup or the first draft. |
| Streamed weights | Logical weight bytes uploaded through the temporary buffers, grouped submissions and wall time waiting to reuse a busy buffer. These bytes are already counted in RAM or file traffic. Final output mapping time is separate. |
| Weight sources | Logical projection bytes served by GPU cache, RAM cache and file over the request. They omit direct row reads such as embeddings, checkpoint hashing and KV uploads. |

For a deeper profile, count command submissions, buffer mappings, bytes copied in each direction and time in file reads per phase. Use GPU timestamp queries only on devices that support them. Keep wall-clock measurements as well to capture worker scheduling and queue waits. Avoid inserting a fence after each dispatch to collect timings.

### GPU profiling overhead

[GPU profiling](BENCHMARK.md#gpu-and-host-profiling) records pass times by operation and by 32-position decode range. Reserve it for diagnosis. Throughput measurements should keep profiling off because adding timestamps changes the command stream.

A Chromium 156 SwiftShader test replayed the pass count of a fully resident 48-layer decoder with one atomic increment per dispatch. Each pass still ran when the [previous profiler](https://github.com/BxMattOG/DS4Web/tree/01022ba) ran out of queries. The final counter verified the dispatch count, and the sum of the new per-range counts and times matched each complete phase.

| Output tokens | Decode passes | Previous valid timestamps (pairs) | New valid timestamps (pairs) |
| ---: | ---: | ---: | ---: |
| 100 | 28,611 | 16,384 | 28,611 |
| 512 | 147,679 | 16,384 | 147,679 |

For 100 outputs, eight warm trials per version alternated order. Median wall time for the dispatch workload rose from 657.4 to 705.4 ms (+7.3%). Median resolve and aggregation time outside the measured interval rose from 8.7 to 11.8 ms. The 512-output test was a single capacity check. These minimal dispatches exaggerate the relative cost of instrumentation compared with a large matrix operation.

A separate two-layer **Synthetic · full** test used a 52-token prompt, 177 outputs and FP32 KV. Across four measured turns per version, all 708 generated IDs, first-token logits and final prompt activations matched. The updated profiler recorded 2,288 of 2,288 passes per turn, up from 2,048. Steady throughput ranged from 32.1 to 39.4 tok/s before and 35.9 to 38.4 tok/s after the change. These ranges overlap. The test establishes coverage and correctness on this fixture. Physical GPU performance still needs a hardware run.


### Check an optimization

Repeat on a discrete GPU and a shared-memory device. Compare the same cache state and prompt. Verify greedy token IDs and stop reasons, sampled output with a fixed random stream, scalar tolerances, memory peaks and behavior at 127/128/129, 511/512/513 and 1,023/1,024/1,025 rows. Exercise abort, device loss, eviction, rejected drafts and exact and partial prefix hits. Publish tradeoffs when a faster steady state raises first-token latency or lowers the maximum usable context.

[Back to DS4Web](../README.md) · [Contributing](../CONTRIBUTING.md)
