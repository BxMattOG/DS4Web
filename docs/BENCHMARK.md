# Benchmark Gemma 4

Use **Benchmark** in the top bar or sidebar, or open **Diagnostics → Benchmark Gemma 4** to compare the current defaults with one change at a time. This measures the same browser build, model, prompts and weight cache throughout a run. Keep the Git commit and driver version alongside each exported file if comparing builds.

## Run a comparison

1. Run `npm start`, open the [local app](http://127.0.0.1:8767/) and select the language GGUF or all its shards. Choose **Selected GGUF** in the benchmark. The three **Synthetic** choices exercise a small two-layer model with partial, full or zero weight residency. For isolated matrices, choose [12B projection test](#full-size-projection-tests).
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
| Is the CPU waiting too often for the GPU? | **[Stream queue depth](#testing-stream-queue-depth)** allows up to 2, 4 or 6 uploads in flight at a fixed window size. | Check elapsed time, fences, waits, peak buffer sizes and output agreement. |
| When should resident decode start tiling? | **[Decode attention threshold](#testing-decode-attention-thresholds)** compares positions 32, 64, 96 and 128. Use a short prompt and enough output to pass position 128. | Check ms per token at matching positions, early tiled steps and greedy IDs. |
| Can FFN decode use the original Q4_0 weights more efficiently? | **[Fixed Q4 FFN decode](#testing-fixed-q4-ffn-decode)** specializes the down projection on resident layers. | Compare steady tok/s, elapsed time, shader setup, active dispatches and greedy IDs at the same residency. |
| Can aligned Q4_0 reads speed up FFN decode? | **[Paired FFN scales](#testing-paired-ffn-scales)** compares the original and repacked down projections in a separate full-residency run. | Check setup time, peak bytes, greedy IDs, paired dispatches, steady tok/s and total time. |
| Does the resident prefix help at the same budget? | **Partial GPU decode** disables the resident prefix. Fully resident decode stays enabled. | Check resident layers, readbacks per decode step, second-token gap and steady throughput. |
| Does removing a readback per paged layer help? | **Paged layer fusion** compares the default with [experimental GPU normalization and residuals](PERFORMANCE.md#experimental-paged-layer-fusion). Use synthetic partial or a GGUF with a limited GPU cache. | Compare prefill and decode readbacks, throughput, greedy IDs and logit differences. A fully resident warm turn may have no eligible layers. |
| Why does prefill slow down on a fully cached integrated GPU? | **Prefill batch size** compares 32, 48, 64 and 96 rows within device limits. Try at least 96 fresh tokens and a longer prompt. | Check actual batches, prefill uploads, submissions and throughput. Short suffixes can produce identical batches. |
| Can larger batches cut weight uploads? | **Wide prefill** compares the default, [adaptive batching](PERFORMANCE.md#experimental-wide-prefill) and supported fixed caps of 128, 160 and 192. Try 156 fresh tokens with a partial GPU cache. | Check prefill time, peak live buffer sizes, streamed bytes, readbacks and output agreement. **Same batches** means the setting did not change the split. |
| Can four prompt tokens share attention reads? | **Four-query prefill** compares the default with shared KV reads in resident and paged text prefill. Use eight or more fresh tokens. | Check prefill time, first-token latency, greedy IDs and logit differences. **Four-query attention inactive** means none of the measured batches used the new shader. |
| Which projection path wins? | **Packed projections** compares the automatic path with portable four- and eight-row kernels. | Check prefill projection counts. Both portable variants bypass subgroup tiling. Batches below eight rows keep the short kernel and single-token decode stays unchanged. |
| Can two FFN output rows share input reads? | **[Two-row FFN prefill](#testing-two-row-ffn-prefill)** computes two output rows for every eight prompt tokens. | Compare prefill tok/s, first-token latency, actual FFN dispatches and numerical agreement against both default runs. |
| Can prefill skip work in a partially filled tile? | **[Partial prefill tiles](#testing-partial-prefill-tiles)** compares two versions of the tiled projection kernel on eligible devices. | Try 52 fresh rows and a 48-row control. Check compact dispatches, prefill time and output agreement. |
| Does GPU KV reuse help? | **GPU KV reuse** disables retained prefill KV and its handoff to decode together. | Check KV reuse and upload bytes, prefill time and the second-token gap. In-memory prompt prefix reuse remains enabled. |
| Does the combined FFN projection help Intel Xe-LPG? | **Intel Xe-LPG FFN** disables the combined gate and up kernel on eligible devices. | Look for `intelGateUp` in the default prefill counters. Only eligible Q4_0 layers use this kernel. |

**Default only** measures the automatic path. **All experiments** shares one default across comparisons and lists unsupported settings. Two-row FFN prefill, Fixed Q4 decode and paired FFN scales run separately. The two decode experiments need resident layers and the paired scale experiment reserves additional weight memory. The default uses the 16 MiB stream and up to 96 rows on eligible devices. A change to a limit can leave actual work unchanged. Inspect fallback warnings and effective counters before attributing a speedup.

### Testing Fixed Q4 FFN decode

Select **Benchmark → Selected GGUF → Fixed Q4 FFN decode (experimental)**. This compares the [specialized shader](PERFORMANCE.md#experimental-fixed-q4-ffn-decode) with the default for the FFN down projection of each resident layer. Both settings bind the same original Q4_0 weight tiles. Prefill, attention, the paged suffix, chat settings and the GGUF file stay unchanged.

1. Choose a model with Q4_0 down projections. Use FP32 KV, 100 output tokens, four measured rounds and profiling off. Replay the same prompt IDs on each device. Start with full residency if possible. With the 12B Q4_0 model and a tied Q8_0 output head, the original weights occupy about 6.71 GiB. Keep space for KV, scratch and browser overhead.
2. Repeat separately with a partial cache, for example 2 GiB of GPU weights and 8 GiB of RAM weights if available. Only fully cached layers use the new shader. The first complete layer must fit. Fully paged or mixed execution, changes in the resident layer count for the same turn after warm-up, and missing Fixed Q4 dispatches stop the comparison.
3. Check greedy IDs, lengths and resident layer counts. Compare **Steady tok/s**, total elapsed time, the second-token gap and peak live buffer sizes. **Max logit Δ** compares the prompt scores, before the specialized kernel runs. A separate profiled run shows the FFN down group, including residual normalization. For a comparison with **Paired FFN scales**, use identical full-residency settings and account for the setup cost in each run.

The final cold trial records `fixedQ4Setup` with the matrix dimensions, number of blocks per row, first-layer weight bytes, extra weight bytes and shader setup time. Shader loading and compilation take place between cold generation and warm-up. The JSON records actual tile dispatches in `phases.decode.projections.fixedQ4Down` and their median in `metrics.fixedQ4Dispatches`. Peak live bytes count GPU buffers allocated by the application, excluding driver memory.

For a quick check without a model, use **Synthetic · full** or **Synthetic · partial**. Both use a two-layer model with 1,024 FFN columns. The partial test uses a 64 KiB GPU weight cache to keep one layer resident. These fixtures exercise short final tiles and are too small to predict 12B throughput.

### Testing paired FFN scales

Use **Benchmark → Selected GGUF → Paired FFN scales (experimental)** to measure the [paired layout](PERFORMANCE.md#experimental-paired-ffn-scales) during generation. The original weights stay available for prefill and the default decoder. Only the comparison decoder reads the second layout, and only for the FFN down projection. The experiment leaves chat, the GGUF file and the attention cutoff unchanged.

1. Choose a Gemma 4 12B model with Q4_0 down projections. Allow **10 GiB of GPU weight cache** if the device has room. With a tied Q8_0 head the weights need at least **8.19 GiB** including 1.48 GiB for the extra layout. Leave additional space for KV, scratch buffers and the browser. The automatic cache is too small. The worker stops if full GPU decode is lost.
2. Keep FP32 KV and profiling off. Use the same prompts across devices, for example 52 opening tokens and 96 follow-up tokens with 48 shared. Try **100 outputs and four measured rounds**. Repeat with a short reply to see how much setup matters. Use a separate profiled run to inspect the FFN down group, which also includes the residual normalization.
3. Check greedy IDs, generated lengths, resident layers and paired dispatches. **Max logit Δ** covers the end of prefill, before the two decode shaders diverge. Compare **Steady tok/s**, first-to-second gap and total wall time. Compare multiple rounds on each adapter before drawing conclusions.
4. To assess startup cost, add shader setup and GPU packing once per session to the paired path. Divide that cost by the measured time saved per decoded token to estimate how many tokens recover it. This estimate only applies when the paired path is faster.

The final cold trial carries `pairedSetup` with `compileMs`, `packMs`, `bytes`, `tiles` and `layers`. Packing runs after cold generation, outside turn timings, and reads the cached weights on the GPU. The header records the combined budget, `pairedScaleBytes` and `minimumGpuBytes`. The trial's `cache.gpuLimit` excludes the reservation. Both measured settings keep both layouts allocated. Peak counts logical live GPU buffers across the turn. The JSON reports `phases.decode.projections.pairedDown` and median `metrics.pairedDispatches` for the paired path.

For a model-free check, use **Synthetic · full**. This sweep widens the two-layer fixture's FFN to 1,024 columns to exercise two sets of 16 Q4_0 blocks and a short last tile. Compare settings within that sweep. Only the Fixed Q4 and paired scale comparisons use the wider fixture.

### Testing two-row FFN prefill

Select **Two-row FFN prefill (experimental)** to compare the [two-row shader](PERFORMANCE.md#two-row-ffn-prefill) with the automatic path. It reads the same Q4_0 weights and reuses input values across two adjacent output rows. The gate, up and down projections must all be Q4_0 for a full block. Attention, decode and chat settings stay unchanged.

1. For a model-free test, choose **12B projection test → Full FFN block → Q4_0 → Resident on GPU**. Start at 48 input rows. Repeat at 49, 52, 55 and 96 for different amounts of work in the final group. **FFN gate** and **FFN down** isolate a single matrix. **Stream from RAM** tests the same shader with uploads.
2. With **Selected GGUF**, use FP32 KV, four output tokens and profiling off. Start with full residency. Replay the same prompt IDs at each setting. A 244-token opening normally gives batches of 96, 96 and 52. Try a follow-up with 145 fresh tokens to exercise a 49-token tail. Check the actual batches and prefix reuse in the export. Repeat at a smaller cache budget separately.
3. Use six measured rounds on the standard portable path. **Default repeat** runs the same code as **Default** in the rotating schedule. Differences between those medians show how much results can move without a kernel change. On devices with tiled prefill or the Intel combined gate and up kernel, an extra **Portable FFN ×8** row isolates the effect of computing two output rows instead of one. Use eight rounds to balance all four settings.
4. Compare elapsed time and Max Δ for projections. For generation, check prefill tok/s, time to first token, maximum prompt logit and hidden-state differences, greedy IDs and peak live buffer bytes. Repeat with GPU profiling to see the individual FFN groups. A gain close to the variation between the defaults needs another run.

The shader runs on batches divisible by eight and uneven batches above 32 tokens. Short uneven tails follow the automatic path. A reused prefix may leave no eligible batches. The summary flags inactive runs and unequal batches. The JSON records actual weight-tile dispatches under `phases.prefill.projections.ffnPairs` or `phases.projection.projections.ffnPairs`, with `ffnSingle` for the extra portable reference. The median appears in `metrics.ffnRowDispatches`. Two-row workgroups reduce the grid width within a dispatch. The number of dispatches stays the same as the one-row portable path.

On adapters that use a different kernel by default, rounding can differ from both portable shaders. The main Max Δ column always uses the warmed automatic path. **Max Δ vs portable** compares the two-row result directly with the warmed one-row portable reference. It covers every output of an isolated projection or the prompt logits for generation. The trial's `portableComparison` also records hidden-state differences and greedy agreement for generation.

### Testing partial prefill tiles

This benchmark changes how packed Q4_0 and Q8_0 projections process the last group of 16 input tokens. It applies to FFN and attention projections. It leaves attention over the KV history, batching and chat defaults unchanged.

1. Choose **12B projection test → Full FFN block → Resident on GPU**, **Q4_0**, **52** input rows and **Partial prefill tiles**. Start with six measured runs and profiling off. Check elapsed time, Max Δ and the compact dispatch count. Repeat at 49 and 56 rows to test one and eight remaining tokens.
2. Try 48 or 64 rows as a control. Both settings run the same kernel. The expected **No compact final tile** message also appears for remainders of 9–15 rows. Use the difference between identical paths to gauge timing noise.
3. Choose **Selected GGUF** and the same comparison. Replay the same prompt and cache budgets with FP32 KV. Compare fresh tokens, actual batches, prefill tok/s, first-token latency, prompt scores and greedy IDs. Repeat with profiling enabled to isolate FFN and other GPU pass times.

The test needs `paths.tiledPrefill`. **All experiments** skips it on other devices. Each eligible batch must have at least eight fresh rows and leave 1–8 rows in its last tile. A 52-row opening qualifies. A 96-token follow-up with 48 reused tokens has 48 fresh rows and serves as a control.

The compact count is the median number of projection dispatches using the specialized pipeline per trial. Each dispatch can contain both full and partial tiles. The JSON records `projections.tiledTail` under `phases.prefill` or `phases.projection`. See [synthetic measurements](PERFORMANCE.md#partial-prefill-tiles).

### Testing decode attention thresholds

**Decode attention threshold** changes when resident layers split attention over the KV history into 32-row tiles and merge the partial results. Resident decode starts tiling at zero-based position **32** on hardware and **128** on adapters WebGPU marks as fallback. The benchmark labels that setting **Default** and runs the other three cutoffs as comparisons. On hardware, **Tile at 128** reproduces the previous behavior. The benchmark overrides leave chat settings, prefill, projection kernels and greedy pairing unchanged.

1. Choose **Selected GGUF**, FP32 KV and a cache that fits the weights. Leave profiling off. Check the adapter, the resident layer count and the absence of file reads. Repeat with a partial cache separately if desired.
2. Use a short opening such as 52 tokens, a follow-up of 96 tokens, 100 output tokens and four measured runs. Replay the same prompts across devices. The first decode position is the total prompt length, including any reused prefix. A 96-token follow-up already uses tiles at thresholds 32, 64 and 96. To sample all four ranges, start below 32 tokens and request 160 outputs.
3. In **Decode by context position**, compare settings **within a column**. At 64–95, for example, 96 and 128 use direct attention while 32 and 64 already use tiles. At 128–159 all four use the same path on eligible devices. Use that column to gauge timing variation. Check the second-token gap and overall steady throughput as well.
4. Check greedy IDs. The main table's logit comparison covers the first token, before the decode kernels run. A match there alone says nothing about rounding during decode. See the [synthetic accuracy checks](PERFORMANCE.md#resident-decode-attention-threshold).

The worker measures milliseconds per token using arrival times. It excludes the first submission with setup. A chained greedy pair returns both tokens together, so its interval contributes one sample divided by two. Pairs spanning two ranges and unpaired tails on the paired path are omitted. Each cell reports the median of per-run medians and the change from the default. Lower is faster. Hover for the exact positions or inspect `summary[].windows` in the export. Each range records inclusive `first` and `last` positions, tokens per sample (`size`) and `ms` statistics.

A dash means no comparable measurements. Comparisons require matching greedy IDs, positions, pairing, resident kernel, layer count and full or partial decode throughout the measured runs. The JSON records the automatic cutoff in `paths.decodeTileThreshold` and each sweep setting in `variants[].decodeTileThreshold`. The table and `result.earlyTileSteps` count distinct single-page positions tiled before 128, including those in the hardware default. The 128 comparison always reports zero. That count includes setup and positions omitted from the timing ranges. **No earlier tiled steps** is expected for fully paged decode, prompts starting at 128 or later, short outputs or devices that cannot allocate the tile scratch space.

### Testing stream queue depth

Chat allows two weight windows in flight. **Stream queue depth** compares this default with four and six in the benchmark worker. The comparison keeps two staging buffers and one future file read. At depth four, for example, the worker can submit four windows before it has to check whether the GPU has finished the first two. Each write and the commands that consume it stay ordered on the same WebGPU queue.

1. Choose **12B projection test → Full FFN block → Stream from RAM**, Q4_0, one row. Repeat with eight rows. Check Max Δ, elapsed time and the number of waits. A single projection may be too short to exercise the limit.
2. Repeat with **Selected GGUF**, FP32 KV, a 2 GiB GPU cache and an 8 GiB RAM cache if available. Use the same prompts on each adapter. Check measured file reads, fresh tokens, greedy IDs and logits. Compare prefill and steady decode separately. A fully resident model should show **No baseline streaming**.
3. For a small functional test, choose **Synthetic · partial**. The dedicated queue experiment scales the window to 1 KiB for all three settings so the tiny matrices need multiple uploads. **All experiments**, full-size projections and real models keep the usual 16 MiB limit. The export records `defaultStreamWindowBytes`.

The table reports median counts for each turn or projection. A **fence** requests notification when the GPU has finished the work submitted so far. A **wait** occurs only when the worker reaches the limit while a fence is still pending. Fewer waits can shift the delay to the final readback. Inspect wall time before drawing conclusions.

**Peak** is the median peak size of live GPU buffers across the whole turn or projection. Queued browser copies and driver memory are outside this count. With 16 MiB windows, two buffers hold up to 32 MiB at every depth, while pending uploads in a stream can represent up to 32, 64 or 96 MiB of data. Stop if memory pressure changes the cache budget.

### Testing four-query prefill

Select **Four-query prefill** under **Compare with default**. Replay the same opening and follow-up with FP32 KV and fixed cache budgets. Use a short opening and a longer prompt, including at least one batch that crosses a 128-row KV page. Compare a partial cache with one that fits all weights. The setting is independent of chat and does not change the prompt batch cap.

Check `result.fourQueryBatches` in the JSON for the number of completed batches that used the shader. An exact prefix hit can leave no work. A tail below eight rows stays on the standard path. With profiling enabled, compare `attentionKv` times alongside whole-turn latency. The first tiled warm-up includes pipeline setup and normally has warm weights. To compare cold starts, use separate fresh chat sessions with the setting off and on. See the [synthetic results](PERFORMANCE.md#experimental-four-query-prefill) for limitations.

### Testing wide prefill

Start with the same FP32 prompts, GPU preference and RAM budget as your baseline. Choose **Wide prefill** with a 2 GiB GPU cache and an 8 GiB RAM cache if the machine can accommodate both. Repeat with the whole model cached. Benchmark settings are independent of chat. The adaptive option targets partial GPU caching. Fixed caps also run with zero or full caching, subject to device and host KV limits.

For an opening of 76 tokens and a 228-token follow-up with 72 reused tokens, expect one opening batch for every setting. On the follow-up, expect 96 + 60 by default, 128 + 28 at 128 and a single 156-row pass at either larger cap. Adaptive should pick 160 with enough memory and a partial cache. Try a longer prompt as well. Watch for **Batch retry**, **Memory fallback**, **File reads** and **Different prefix reuse** before comparing timings.

The dedicated **Wide prefill** comparison reports the median of each trial's peak live GPU buffer size during prefill. The JSON includes `phases.prefill.peakBufferBytes` and supported `wideRows`. This counts buffers created in the worker and still awaiting explicit destruction, including resident weights, KV and pooled scratch. Actual VRAM use can differ due to queued operations, browser allocations and driver behavior. Only the dedicated **Wide prefill** and **Stream queue depth** experiments track live buffer sizes.

## Full-size projection tests

In **Benchmark**, set **Workload** to **12B projection test**. This mode generates deterministic Q4_0 or Q8_0 blocks as the cache requests rows. It uses the model's real matrix dimensions, tile keys, weight cache and projection shaders. Setup and cold generation are excluded from measured medians. A warm trial must obtain every weight byte from its chosen cache or the run stops with an explanation.

| Goal | Suggested settings | What to check |
| --- | --- | --- |
| Test the upload path | FFN gate, Q4_0, RAM, 1 row, Weight streaming | A 3,840 × 15,360 matrix occupies 31.64 MiB. The 4, 8 and 16 MiB settings should produce distinct window counts. |
| Measure gate, up, activation and down together | Full FFN block, Q4_0, RAM, 1 row | Compare wall time and slot waits with the gate alone. The three matrices use about 95 MiB. |
| Test paged layer fusion | Sliding output + FFN, Q4_0, RAM, 1 or 8 rows, Paged layer fusion | The two paths apply the same four projections, normalization, residuals and output scale. Compare two maps against one and check Max Δ. The single-row test reuses decode buffers. |
| Compare prefill kernels | Full FFN block, resident on GPU, 8 or more rows, Packed projections | Check for a duplicate of the default kernel. Try 32 or 96 rows on hardware that supports them. |
| Isolate attention projections | Sliding QKV, global QK or either attention output | Global attention shares K and V. These tests cover the linear projections. Use a generation profile to include attention over KV history. |
| Isolate the vocabulary matrix | Vocabulary scores, 1 row | The 262,144-row matrix needs 540 MiB at Q4_0 or 1,020 MiB at Q8_0 plus temporary space. |

Selecting **Sliding output + FFN** selects **Paged layer fusion** automatically. This comparison starts from a generated attention result. It excludes QKV projections and attention over the history. The unfused timing includes host normalization. For generation, the benchmark always starts from the standard path regardless of the chat checkbox.

The result is a single operation's wall time, including transfers and output mapping. **Rows/s** refers to input vectors, so it cannot be compared directly with end-to-end generation throughput. **Max Δ** compares every output element to the warmed automatic kernel. A difference of zero establishes agreement for these inputs only. The standalone FFN uses the projection path. Intel's combined resident-layer kernel requires a generation run.

The `ds4web-gemma-projection/1` export includes matrix shapes, seeds, format, weight location, batch size and per-trial `phases.projection` data. The cache's `fileBytes` counter represents generated bytes during cold setup. It must be zero during warm runs. No model file is opened.

## GPU and host profiling

Measure throughput with profiling off first. Then repeat a comparison with **Profile GPU passes and host calls** enabled. Under **Timing breakdown**, select a setting and turn. The table shows medians in milliseconds. Profiling changes pass boundaries and adds CPU work, so compare timings within one mode.

- **GPU pass total** sums timestamp differences within a phase. The worker requests the optional WebGPU `timestamp-query` feature only for a profiling run. It splits fused passes to isolate QKV, attention and KV, attention output, FFN gate, up and down, and vocabulary scores. Groups include adjacent work such as normalization, residuals, activation or greedy reduction. Combined gate/up remains a single group. Compare with the path counters in the JSON.
- **Between GPU passes** measures gaps between consecutive timestamp pairs. These intervals can include copies, queue scheduling and host delays. They cannot establish GPU idle time. Overlapping ranges suppress the gap metric. A browser can round short passes to zero.
- **Host to first submit** measures preparation time from each phase's start. **Host queue writes** and **Host submissions** time the JavaScript WebGPU calls. **Mapped uploads** covers allocation through the first unmap, including the CPU copy. **Upload queue wait**, **Readback wait** and **Stream slot wait** measure existing waits. These intervals can overlap one another and GPU work. Avoid summing them.
- When timestamps are unavailable or the optional device request fails, the worker keeps host timings. The header records `profiling` as `off`, `host` or `gpu`. If a later query read fails, the affected trials carry `profileError`. Missing values appear as dashes.
- **Decode coverage** counts valid GPU timestamp pairs against all attempted decode passes across measured runs. A skipped or invalid pair excludes that run's phase from GPU medians. Wall time and host counters remain available. The export retains `passes`, `skipped`, `invalid`, `zero` and `overlaps`.
- **GPU decode by context position** breaks down GPU time for each 32-position range, including the first and last partial ranges. Positions are zero-based and include reused prompt tokens. Compare the same ranges across settings. For each run, the profiler divides each group's total by the number of positions in that range. The table shows medians of those averages across complete runs with matching ranges. The columns are independent medians and may not add up to the total.

#### Reading the position breakdown

GPU timestamps measure the passes for each encoded position. They include the first decode step and distinguish both rows of a chained greedy pair, even when it crosses a boundary. A stop token can leave an extra encoded row. If a retry moves backward, the profiler omits ambiguous ranges. The separate [wall-clock comparison](#testing-decode-attention-thresholds) uses token arrival times and excludes setup and pairs spanning a boundary.

For a 52-token prompt and 100 output tokens, expect positions 52–63, 64–95, 96–127 and 128–150 when generation reaches the limit. The first output comes from prompt scoring. The other 99 positions each use 289 passes in the fully resident 48-layer decoder. Check for **28,611 of 28,611** valid passes per run before comparing attention and FFN costs. A 96-token follow-up starts at position 96 even if the worker reuses half its prompt.

The JSON records totals for each range in `trials[].phases.decode.gpu.windows`. Each entry contains inclusive `first` and `last` positions, `passes`, `passMs` and per-operation `groups`. The per-step medians appear in `summary[].profile.decode.windows` alongside `profile.decode.coverage`.

#### Timestamp capacity

Before timing starts, the profiler reserves decode timestamps for six passes per layer plus vocabulary scoring for each possible decode step. It rounds up to sets of 2,048 passes. The minimum per generation phase is 16,384 passes for a GGUF and 2,048 for synthetic weights. If a phase needs more, for example when paging splits projections, that phase grows before the next trial using the observed count. The first overrun stays marked incomplete. The header records the starting reservations in `initialPassesByPhase` and the ceiling in `maxPassesPerPhase`. Each trial reports the actual `gpu.capacity` for each timed phase.

Generation is limited to 262,144 passes per phase, or 4 MiB each of resolve and readback buffer space per phase at that limit. The standalone projection test retains its 2,048-pass budget. Each profiled trial resolves all phases with a single extra submission and mapping after measurement. Shorten the prompt or output if passes are still skipped at the ceiling. See [GPU profiling overhead](PERFORMANCE.md#gpu-profiling-overhead) for synthetic measurements.

## Reading the results

To measure initialization from model load through the first token, use the [startup trace](PERFORMANCE.md#compiling-webgpu-pipelines-on-demand). The benchmark dialog times generation after model setup, including pipelines first used during that generation.

The worker loads the model and prepares fixed prompts once. It runs one cold default pass, warms each setting once, then alternates forward and reverse order, rotating the starting point after each pair of rounds. Weights and compiled pipelines stay warm. Each opening starts with an empty prompt cache. Only its follow-up can reuse that opening's prefix. Greedy generation excludes media, speculative assistants and disk checkpoints.

- **Prefill tok/s** divides fresh prompt tokens by prefill time. Time to first token starts at generation entry with IDs prepared. It includes prefix handling, prefill and first-token scoring. Model loading, tokenization and rendering are excluded.
- **Gap** is the interval from the first emitted token to the second. **Steady tok/s** divides the remaining token count by elapsed time from the second token to the last. The JSON also includes throughput from the first token onward. Very short generations can leave metrics unavailable. Paired GPU steps can emit adjacent tokens together.
- Each measured setting reports a median, range and sample count per metric. Percentages compare medians with the default on the same turn. Positive throughput changes and negative latency changes are improvements. Rerun close results and inspect the range. A shared cache that shrinks under memory pressure can affect later settings.
- **Greedy IDs** compares the emitted sequence with the default warm-up for that turn. **Max logit Δ** covers the first output distribution after suppression. The report also checks the final prefill hidden row and records the first differing token index, starting at zero. These checks cover one precision per run and cannot establish corpus perplexity or quality.

## JSON and privacy

The `ds4web-gemma-benchmark/1` download contains settings, adapter and browser information, model size and layout, prompt counts and hashes, individual trials and the measured summary. Each hash is SHA-256 over the prompt's unsigned 32-bit little-endian IDs. Hashes can identify known prompts. Review the file before sharing. The report excludes prompt text, raw token IDs, generated text, filenames and weights.

Each trial records `fresh`, `reused`, attempted `batches`, token arrival times in milliseconds, effective cache sizes and the actual decode path. Counters are grouped by `prefill`, `head` (first-token scoring) and `decode` (including setup). With profiling off, the worker observes WebGPU calls without adding a fence or a readback.

- `submissions` counts queue submissions. `readbacks` counts read mappings. `uploadBytes` sums queue writes and the allocated size of buffers mapped at creation. These are API-level estimates of traffic. Use pass timestamps for GPU compute intervals. Measuring physical bus traffic requires a hardware profiler.
- `gpuHits`, `ramHits` and `fileBytes` count bytes handled by the projection weight cache. Separate embedding reads and operating system file caching are outside these counters.
- `streamBytes` is a subset of uploads. `streamFences` counts completion requests from the weight stream. `streamWaits` counts waits on pending requests and `streamWaitMs` measures their elapsed time. It can overlap other work. Projection counters count encoded tiles, including retries. The separate `projections.pagedFfn` entry counts completed fused layer calls per phase. Generation also reports the total as `result.pagedFusions` when requested. Resident decode steps and KV transfers appear under `result`.

## Reproducing the synthetic check

On Chromium 156 with SwiftShader, the **Synthetic · partial** fixture ran the original **All experiments** sweep before paged fusion and wide prefill were added with FP32 KV, four output tokens and three measured repetitions. For exact replay, generate the two JSON arrays in a JavaScript console and paste each result into its own field.

```js
JSON.stringify([2, ...Array(71).fill(75), 76])
JSON.stringify([2, ...Array(71).fill(75), ...Array(156).fill(77)])
```

The check completed 90 turns including 66 measured turns. Every measured follow-up reused 72 of 228 tokens. Greedy IDs matched throughout. The largest first-token score difference was 1.04 × 10⁻⁷ with 48-row batches. For the 156 fresh tokens, the default made 20 prefill submissions versus 36 with streaming off. It needed 10 prefill readbacks versus 25 at 32 rows. Partial decode used 18 readbacks across three steps versus 27 when disabled.

The small matrices fit every nonzero stream window in this check. Software adapter timings cannot predict the best window size or kernel for a physical GPU. The Intel-specific comparison is skipped on SwiftShader.

## Full-size FFN example

On Chromium 156 with SwiftShader, the Q4_0 **Full FFN block** test streamed 99,532,800 bytes of generated weights from RAM per trial. With one input row and profiling enabled, three warm runs per setting gave these medians.

| Window | Submissions | Wall ms | GPU pass ms | Stream slot wait ms | Upload queue wait ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 MiB (default) | 6 | 2,668.2 | 2,605.4 | 1,824.1 | 0 |
| 8 MiB | 12 | 2,709.7 | 2,678.3 | 2,259.0 | 0 |
| 4 MiB | 24 | 2,624.9 | 2,619.6 | 2,366.8 | 0 |
| Off | 24 | 2,728.9 | 2,690.8 | 0 | 1,859.6 |

All measured outputs matched the warmed default exactly. Turning streaming off moved the wait from staging slots to the ordinary upload queue. The default cut submissions by 75% versus streaming off, while median wall time fell by only 2.2%. The software adapter results illustrate why a lower submission count alone cannot identify the best setting for a physical GPU.
