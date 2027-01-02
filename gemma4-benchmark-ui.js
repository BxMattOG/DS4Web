import { benchmarkSummary, supportsFfnPairTest } from "./gemma4-benchmark-report.js";
import { decodeTileThresholds } from "./gemma4-decode-tiles.js";

const hints = {
    stream: "Compare the default 16 MiB stream window with 4 MiB, 8 MiB and streaming off. Use a GPU cache smaller than the model.",
    queue: "Compare 2, 4 and 6 weight windows in flight using two buffers. Use RAM weights or a partial GPU cache. Peak counts live GPU buffers. Check elapsed time as well as waits.",
    wide: "Compare adaptive prefill with fixed caps of up to 128, 160 and 192 rows. Use a partial GPU cache and more than 96 new tokens. Peak shows the size of live GPU buffers during prefill.",
    "four-query": "Share keys and values across four queries in text prefill. Use at least eight fresh tokens. Compare warm prefill time and output agreement. The first run includes shader setup.",
    "prefill-pairs": "Share eight tokens of input between two Q4_0 FFN output rows. Try 96 or 52 fresh rows and six runs. Default repeat measures timing variation.",
    "prefill-tail": "Skip unused projection work when the last 16-token tile holds 1–8 rows. Try 52 fresh rows, then 48 as a control. Requires tiled prefill.",
    batch: "Compare 32, 48, 64 and 96 rows where supported. Use at least 96 new tokens to exercise all sizes.",
    "decode-tiles": "Compare tiled resident attention starting at 32, 64, 96 and 128. Hardware defaults to 32 and fallback adapters to 128. Try a prompt under 32 tokens and 160 outputs with profiling off.",
    "fixed-q4": "Specialize the resident FFN down projection for Q4_0. Reuse the original weights with a full or partial GPU cache. Try 100 outputs and 4 runs with profiling off.",
    "paired-scales": "Compare resident FFN decode with paired Q4_0 scales. Use Selected GGUF with a 10 GiB GPU cache or Synthetic · full. The 12B layout needs 1.48 GiB extra within the cache limit. Try 100 outputs and 4 runs.",
    partial: "Disable partial GPU decode while keeping the weight cache. Full GPU decode stays enabled.",
    fusion: "Keep the attention output and feed-forward block on the GPU for paged layers. Compare prefill and decode readbacks with a partial or zero GPU weight cache.",
    packed: "Compare the automatic path with the portable four- and eight-row projection kernels.",
    kv: "Disable GPU KV retention across prefill batches and the handoff to decode. Prompt prefix reuse stays enabled.",
    intel: "Disable the combined gate and up projection on the Intel Xe-LPG portable path.",
    all: "Run the shared comparisons against one default. Two-row FFN prefill, Fixed Q4 and paired FFN scales run separately. Unsupported comparisons are listed in the report.",
    default: "Measure the current automatic kernels with the selected cache budgets.",
};
const field = (name) => document.getElementById("benchmark-" + name);
const value = (name) => field(name).value;
const limit = (name) => value(name) === "" ? null : field(name).valueAsNumber;
const bytes = (n) => n < 1024 ** 2 ? (n / 1024).toFixed(0) + " KiB" : (n / 1024 ** 2).toFixed(0) + " MiB";

function settings(files) {
    const source = value("source"), exact = field("exact").checked;
    const common = { source, profile: field("profile").checked, repeats: limit("repeats"), powerPreference: value("power") };
    if (source === "micro") return {
        ...common, operation: value("operation"), location: value("location"), format: value("format"),
        batch: Number(value("batch")), experiment: value("sweep"),
    };
    if (source === "model" && !files.length) throw new Error("Choose your GGUF in the chat window first, or select synthetic weights.");
    function tokens(name) {
        const input = value(name + "-ids").trim();
        if (!input && name === "followup") return null;
        try {
            const ids = JSON.parse(input);
            if (Array.isArray(ids) && ids.length && ids.every((id) => Number.isSafeInteger(id) && id >= 0)) return ids;
        } catch { /* Show the same guidance for malformed JSON and invalid IDs. */ }
        throw new Error("Enter " + name + " IDs as a nonempty JSON array of nonnegative integers.");
    }
    return {
        ...common, experiment: value("experiment"),
        maxTokens: limit("tokens"), half: value("precision") === "FP16",
        weightCache: { gpuGiB: limit("gpu"), ramGiB: limit("ram") },
        exact, opening: exact ? tokens("opening") : value("opening"),
        assistant: exact ? "" : value("assistant"), followup: exact ? tokens("followup") : value("followup"),
    };
}

function renderGpuWindows(decode, labels) {
    const coverage = field("gpu-coverage"), table = field("gpu-positions");
    coverage.hidden = !decode?.coverage;
    const windows = decode?.windows ?? [];
    field("gpu-windows").hidden = !windows.length;
    if (!decode?.coverage) return;
    const { valid, total, completeRuns, runs } = decode.coverage;
    coverage.textContent = `Valid GPU timings for ${valid.toLocaleString()} of ${total.toLocaleString()} decode passes · ` +
        `${completeRuns} of ${runs} runs complete`;
    table.replaceChildren();
    if (!windows.length) return;
    const keys = Object.keys(labels).filter((key) => windows.some((w) => w.groups[key]));
    const header = table.createTHead().insertRow(), body = table.createTBody();
    for (const label of ["Positions", "Total", ...keys.map((key) => labels[key])]) {
        const th = document.createElement("th");
        th.textContent = label;
        header.append(th);
    }
    for (const { first, last, passMs, groups } of windows) {
        const row = body.insertRow();
        row.insertCell().textContent = first === last ? first : first + "–" + last;
        renderMetric(row.insertCell(), passMs, 3);
        for (const key of keys) renderMetric(row.insertCell(), groups[key], 3);
    }
}

function renderProfile(rows) {
    const select = field("sample"), table = field("timings");
    field("breakdown").hidden = !rows[0]?.profile;
    if (!rows[0]?.profile) return;
    const previous = select.value;
    select.replaceChildren(...rows.map((row) =>
        new Option([row.turn, row.label].filter(Boolean).join(" · "), [row.turn, row.variant].join("/"))));
    select.value = previous;
    if (select.selectedIndex < 0) select.selectedIndex = 0;
    function draw() {
        const { profile } = rows[select.selectedIndex];
        const phases = Object.values(profile);
        table.replaceChildren();
        const header = table.createTHead().insertRow(), body = table.createTBody();
        for (const name of ["Median ms", ...Object.keys(profile)]) {
            const th = document.createElement("th");
            th.textContent = ({ head: "First score", prefill: "Prefill", decode: "Decode", projection: "Projection" })[name] ?? name;
            header.append(th);
        }
        function line(title, get) {
            const values = phases.map(get);
            if (!values.some(Boolean)) return;
            const row = body.insertRow();
            row.insertCell().textContent = title;
            for (const metric of values) {
                const cell = row.insertCell();
                cell.textContent = metric ? metric.median.toFixed(3) : "—";
                if (metric) cell.title = metric.n + " samples";
            }
        }
        line("GPU pass total", (p) => p.passMs);
        const groups = { qkv: "QKV", attentionKv: "Attention and KV", attentionOutput: "Attention output",
            ffnGate: "FFN gate", ffnUp: "FFN up and activation", ffnGateUp: "FFN gate and up",
            ffnDown: "FFN down", vocabulary: "Vocabulary scores", projection: "Other projection" };
        renderGpuWindows(profile.decode, groups);
        for (const [key, title] of Object.entries(groups)) line(title, (p) => p.groups[key]);
        line("Between GPU passes", (p) => p.gapMs);
        line("Host to first submit", (p) => p.host.firstSubmitMs);
        line("Host queue writes", (p) => p.host.writeMs);
        line("Mapped uploads", (p) => p.host.mappedUploadMs);
        line("Host submissions", (p) => p.host.submitMs);
        line("Upload queue wait", (p) => p.host.drainWaitMs);
        line("Readback wait", (p) => p.host.mapWaitMs);
        line("Stream slot wait", (p) => p.streamWaitMs);
    }
    select.onchange = draw;
    draw();
}

function renderMetric(cell, metric, digits = 2) {
    cell.textContent = metric ? metric.median.toFixed(digits) : "—";
    if (!metric) return;
    if (metric.changePct !== undefined) {
        const change = document.createElement("small");
        change.textContent = (metric.changePct > 0 ? "+" : "") + metric.changePct.toFixed(1) + "%";
        cell.append(change);
    }
    const precision = Math.max(digits, 2);
    cell.title = `${metric.min.toFixed(precision)} – ${metric.max.toFixed(precision)} (${metric.n} samples)`;
}

function renderDecodeWindows(rows) {
    const table = field("decode-body");
    table.replaceChildren();
    field("decode-windows").hidden = !rows.some((row) => row.windows);
    for (const { turn, label, variant, windows } of rows) {
        if (!windows) continue;
        const row = table.insertRow();
        if (variant === "default") row.className = "baseline";
        row.insertCell().textContent = (turn === "opening" ? "Opening" : "Follow-up") + " · " + label;
        for (const band of decodeTileThresholds) {
            const cell = row.insertCell(), sample = windows[band];
            renderMetric(cell, sample?.ms);
            if (sample) cell.title = `Positions ${sample.first}–${sample.last} · ` + cell.title;
        }
    }
}

function render(report) {
    const body = field("body"), notes = field("notes");
    const rows = benchmarkSummary(report), micro = report.source === "micro";
    field("micro-head").hidden = field("micro-help").hidden = !micro;
    field("chat-head").hidden = field("chat-help").hidden = micro;
    renderProfile(rows);
    renderDecodeWindows(rows);
    field("results").hidden = !rows.length && !report.skipped.length;
    body.replaceChildren();
    notes.textContent = report.skipped.join(" ");
    if (report.experiment === "prefill-pairs") {
        notes.textContent = "Default repeat runs the same code as Default. Compare both before interpreting small timing changes.";
        if (report.variants.some((v) => v.ffnRows === 1)) notes.textContent += " Portable FFN ×8 uses one output row per workgroup.";
    }
    const fixed = report.trials.find((t) => t.fixedQ4Setup)?.fixedQ4Setup;
    if (fixed) {
        notes.textContent = `Fixed Q4 uses the original ${fixed.columns} × ${fixed.rows} weights. Shader setup took ${fixed.compileMs.toFixed(1)} ms. No repacking or extra weight buffers.`;
    }
    const setup = report.trials.find((t) => t.pairedSetup)?.pairedSetup;
    if (setup) {
        notes.textContent = `One-time setup used ${bytes(setup.bytes)} for ${setup.layers} layers. Shader setup took ${setup.compileMs.toFixed(1)} ms and GPU packing took ${setup.packMs.toFixed(1)} ms. Both layouts stay allocated during timing.`;
    }
    let last;
    for (const { turn, label, variant, runs, metrics, idsMatch, maxAbsLogitDiff, maxAbsDiff, notes } of rows) {
        if (!micro && last !== turn) {
            const trial = report.trials.find((t) => t.turn === turn && t.stage === "measured" && t.variant === "default");
            const heading = document.createElement("th");
            heading.colSpan = 8;
            const path = trial.decodeMode === "none" ? "no decode step" :
                `${trial.decodeMode} decode (${trial.residentLayers}/${report.layers} resident layers)`;
            heading.textContent = (turn === "opening" ? "Opening" : "Follow-up") +
                ` · ${trial.fresh} new · ${trial.reused} reused · default ${path}`;
            body.insertRow().append(heading);
            last = turn;
        }
        const row = body.insertRow();
        if (variant === "default") row.className = "baseline";
        const setting = row.insertCell();
        setting.textContent = label;
        if (metrics.peakBufferBytes) {
            const peak = document.createElement("small");
            peak.textContent = bytes(metrics.peakBufferBytes.median) + " peak";
            setting.append(peak);
        }
        if (report.experiment === "queue") {
            const counts = document.createElement("small");
            const count = (n, name) => n + " " + name + (n === 1 ? "" : "s");
            counts.textContent = count(metrics.streamFences.median, "fence") + ", " + count(metrics.streamWaits.median, "wait");
            setting.append(counts);
        }
        if (report.experiment === "paired-scales" || report.experiment === "fixed-q4") {
            const detail = document.createElement("small");
            detail.textContent = metrics.elapsedMs.median.toFixed(1) + " ms total";
            if (metrics.fixedQ4Dispatches) detail.textContent += " · " + metrics.fixedQ4Dispatches.median + " Fixed Q4 dispatches";
            if (metrics.pairedDispatches) detail.textContent += " · " + metrics.pairedDispatches.median + " paired dispatches";
            setting.append(detail);
        }
        if (metrics.earlyTileSteps?.median) {
            const activity = document.createElement("small");
            const n = metrics.earlyTileSteps.median;
            activity.textContent = n + " early tiled step" + (n === 1 ? "" : "s");
            setting.append(activity);
        }
        if (metrics.ffnRowDispatches?.median) {
            const activity = document.createElement("small");
            const n = metrics.ffnRowDispatches.median;
            activity.textContent = n + " FFN dispatch" + (n === 1 ? "" : "es");
            if (metrics.portableDiff) {
                const delta = metrics.portableDiff.max;
                activity.textContent += " · Max Δ vs portable " + (delta ? delta.toExponential(2) : "0");
            }
            setting.append(activity);
        }
        if (metrics.tailDispatches?.median) {
            const activity = document.createElement("small");
            const n = metrics.tailDispatches.median;
            activity.textContent = n + " compact dispatch" + (n === 1 ? "" : "es");
            setting.append(activity);
        }
        if (notes.length) {
            const caveat = document.createElement("small");
            caveat.textContent = notes.join(", ");
            setting.append(caveat);
        }
        row.insertCell().textContent = runs;
        const keys = micro ? ["elapsedMs", "rowsPerSecond", "submissions", "streamWindows", "streamWaitMs"]
            : ["prefillTps", "steadyTps", "firstMs", "secondGapMs"];
        for (const key of keys) {
            const metric = metrics[key], cell = row.insertCell();
            const digits = ["submissions", "streamWindows"].includes(key) && Number.isInteger(metric?.median) ? 0 : 2;
            renderMetric(cell, metric, digits);
        }
        const difference = micro ? maxAbsDiff : maxAbsLogitDiff;
        row.insertCell().textContent = difference ? difference.toExponential(2) : "0";
        if (!micro) row.insertCell().textContent = idsMatch ? "Match" : "Differ";
        if (micro ? difference > 0 : !idsMatch) row.classList.add("warning");
    }
}

export function setupGemmaBenchmark(run, fileInput) {
    const dialog = document.getElementById("gemma-benchmark");
    const status = field("status"), stop = field("stop"), save = field("export"), progress = field("progress");
    let report, cancel, initialized = false;
    function refresh() {
        const micro = value("source") === "micro";
        field("micro").hidden = field("micro-sweep").hidden = field("batch-field").hidden = !micro;
        field("generation-sweep").hidden = field("token-field").hidden = field("tokens").disabled = micro;
        field("prompts").hidden = field("precision-field").hidden = micro;
        field("profile-info").hidden = !field("profile").checked;
        const experiment = field("experiment");
        experiment.querySelector('[value="fixed-q4"]').disabled = value("source") === "paged";
        experiment.querySelector('[value="paired-scales"]').disabled = !["model", "full"].includes(value("source"));
        if (experiment.selectedOptions[0]?.disabled) experiment.value = "default";
        if (micro) {
            field("batch").disabled = value("operation") === "vocabulary";
            if (field("batch").disabled) field("batch").value = "1";
            const sweep = field("sweep");
            sweep.querySelector('[value="fusion"]').disabled = value("operation") !== "pagedFfn";
            for (const name of ["stream", "queue"]) {
                sweep.querySelector(`[value="${name}"]`).disabled = value("location") === "gpu";
            }
            for (const name of ["packed", "prefill-tail"]) {
                sweep.querySelector(`[value="${name}"]`).disabled = Number(value("batch")) < 8;
            }
            sweep.querySelector('[value="prefill-pairs"]').disabled =
                !supportsFfnPairTest(value("operation"), value("format"), Number(value("batch")));
            if (sweep.selectedOptions[0]?.disabled) sweep.value = "default";
            field("size").textContent = "Generating dimensions…";
            import("./gemma4-microbenchmark.js").then(({ projectionPlan }) => {
                if (value("source") !== "micro") return;
                const { matrices, weightBytes } = projectionPlan(settings(fileInput.files));
                const shape = matrices.map((m) => m.columns + " × " + m.rows).join(", ");
                field("size").textContent = shape + " · " + bytes(weightBytes) +
                    " of generated weights plus temporary buffers. No GGUF required. Use RAM for streaming tests and at least 8 rows for packed comparisons.";
            }).catch(() => { field("size").textContent = "Could not estimate projection size."; });
        }
        field("hint").textContent = micro && value("sweep") === "stream"
            ? "Compare the default 16 MiB stream window with 4 MiB, 8 MiB and streaming off."
            : hints[value(micro ? "sweep" : "experiment")];
        field("cache").hidden = field("gpu").disabled = field("ram").disabled = value("source") !== "model";
        field("ids").hidden = !field("exact").checked;
        field("text").hidden = field("exact").checked;
    }
    function openBenchmark() {
        if (!initialized) {
            initialized = true;
            if (!fileInput.files.length) field("source").value = "partial";
            for (const key of ["gpu", "ram"]) field(key).value = document.getElementById(key + "-weight-cache").value;
        }
        refresh();
        dialog.showModal();
    }
    for (const button of document.querySelectorAll("[data-benchmark]")) button.addEventListener("click", openBenchmark);
    fileInput.addEventListener("change", () => {
        field("source").value = fileInput.files.length ? "model" : "partial";
    });
    field("operation").addEventListener("change", () => {
        if (value("operation") === "pagedFfn") field("sweep").value = "fusion";
    });
    field("form").addEventListener("change", refresh);
    stop.addEventListener("click", () => {
        stop.disabled = true;
        status.textContent = "Stopping after the current operation…";
        cancel();
    });
    save.addEventListener("click", () => {
        const json = JSON.stringify({ ...report, summary: benchmarkSummary(report) }, null, 2);
        const link = document.createElement("a");
        link.href = URL.createObjectURL(new Blob([json], { type: "application/json" }));
        link.download = `ds4web-gemma-${report.source}-${report.experiment}-${report.started.replaceAll(":", "-")}.json`;
        link.click();
        setTimeout(() => URL.revokeObjectURL(link.href), 30000);
    });
    field("form").addEventListener("submit", (event) => {
        event.preventDefault();
        let benchmark;
        try { benchmark = settings(fileInput.files); }
        catch (error) {
            status.textContent = error.message;
            return;
        }
        report = null;
        field("settings").open = false;
        field("results").hidden = field("device").hidden = save.disabled = true;
        stop.hidden = stop.disabled = progress.hidden = false;
        progress.removeAttribute("value");
        status.textContent = "Starting benchmark…";
        cancel = run({ benchmark, files: benchmark.source === "model" ? [...fileInput.files] : [] }, {
            benchmark({ benchmarkHeader: header, benchmarkTrial: trial, progress: message }) {
                if (header) {
                    report = { ...header, status: "running", trials: [] };
                    const { adapter, budget, rowLimit, precision } = header;
                    const gpu = [adapter.vendor, adapter.architecture].filter(Boolean).join(" ") || "Unknown adapter";
                    field("device").hidden = false;
                    const weights = header.source === "model" ? header.quantization : "Synthetic " + header.source;
                    const workload = header.source === "micro"
                        ? [field("operation").selectedOptions[0].textContent, header.format,
                            header.batch + (header.batch === 1 ? " input row" : " input rows"),
                            bytes(header.weightBytes) + " " + header.location.toUpperCase()]
                        : [weights, precision + " KV", bytes(budget.gpuLimit) + " GPU", bytes(budget.ramLimit) + " RAM", "default up to " + rowLimit + " rows"];
                    if (header.experiment === "queue") workload.push(bytes(header.defaultStreamWindowBytes) + " stream windows");
                    if (header.profiling === "gpu") workload.push("GPU timestamps enabled");
                    if (header.profiling === "host") workload.push("GPU timestamps unavailable, host timings only");
                    field("device").textContent = [gpu, ...workload].join(" · ");
                    progress.max = header.total;
                    progress.value = 0;
                    render(report);
                } else if (trial) {
                    report.trials.push(trial);
                    progress.value = report.trials.length;
                    save.disabled = false;
                    if (trial.stage === "measured") render(report);
                } else if (message) status.textContent = message;
            },
            finish(_usage, error, state) {
                progress.hidden = stop.hidden = true;
                if (report) report.status = state === "pass" ? "complete" : state === "stopped" ? "stopped" : "failed";
                const unit = report?.source === "micro" ? "trials" : "turns";
                status.textContent = error ?? `Complete. All ${report.total} ${unit} finished.`;
                if (error && !report?.trials.length) field("settings").open = true;
            },
        });
    });
}
