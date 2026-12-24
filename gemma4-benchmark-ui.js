import { benchmarkSummary } from "./gemma4-benchmark-report.js";

const hints = {
    stream: "Compare the default 16 MiB stream window with 4 MiB, 8 MiB and streaming off. Use a GPU cache smaller than the model.",
    batch: "Compare 32, 48, 64 and 96 rows where supported. Use at least 96 new tokens to exercise all sizes.",
    partial: "Disable partial GPU decode while keeping the weight cache. Full GPU decode stays enabled.",
    packed: "Compare the automatic path with the portable four- and eight-row projection kernels.",
    kv: "Disable GPU KV retention across prefill batches and the handoff to decode. Prompt prefix reuse stays enabled.",
    intel: "Disable the combined gate and up projection on the Intel Xe-LPG portable path.",
    all: "Run each comparison separately against one default. Unsupported comparisons are listed in the report.",
    default: "Measure the current automatic kernels with the selected cache budgets.",
};
const field = (name) => document.getElementById("benchmark-" + name);
const value = (name) => field(name).value;
const limit = (name) => value(name) === "" ? null : field(name).valueAsNumber;
const bytes = (n) => n < 1024 ** 2 ? (n / 1024).toFixed(0) + " KiB" : (n / 1024 ** 2).toFixed(0) + " MiB";

function settings(files) {
    const source = value("source"), exact = field("exact").checked;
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
        source, experiment: value("experiment"), powerPreference: value("power"),
        repeats: limit("repeats"), maxTokens: limit("tokens"), half: value("precision") === "FP16",
        weightCache: { gpuGiB: limit("gpu"), ramGiB: limit("ram") },
        exact, opening: exact ? tokens("opening") : value("opening"),
        assistant: exact ? "" : value("assistant"), followup: exact ? tokens("followup") : value("followup"),
    };
}

function render(report) {
    const body = field("body"), notes = field("notes");
    const rows = benchmarkSummary(report);
    field("results").hidden = !rows.length && !report.skipped.length;
    body.replaceChildren();
    notes.textContent = report.skipped.join(" ");
    let last;
    for (const { turn, label, variant, runs, metrics, idsMatch, maxAbsLogitDiff, notes } of rows) {
        if (last !== turn) {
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
        if (notes.length) {
            const caveat = document.createElement("small");
            caveat.textContent = notes.join(", ");
            setting.append(caveat);
        }
        row.insertCell().textContent = runs;
        for (const key of ["prefillTps", "steadyTps", "firstMs", "secondGapMs"]) {
            const metric = metrics[key], cell = row.insertCell();
            cell.textContent = metric ? metric.median.toFixed(2) : "—";
            if (metric?.changePct !== undefined) {
                const change = document.createElement("small");
                change.textContent = (metric.changePct > 0 ? "+" : "") + metric.changePct.toFixed(1) + "%";
                cell.append(change);
            }
            if (metric) cell.title = `${metric.min.toFixed(2)} – ${metric.max.toFixed(2)} (${metric.n} samples)`;
        }
        row.insertCell().textContent = maxAbsLogitDiff ? maxAbsLogitDiff.toExponential(2) : "0";
        row.insertCell().textContent = idsMatch ? "Match" : "Differ";
        if (!idsMatch) row.classList.add("warning");
    }
}

export function setupGemmaBenchmark(run, fileInput) {
    const dialog = document.getElementById("gemma-benchmark");
    const status = field("status"), stop = field("stop"), save = field("export"), progress = field("progress");
    let report, cancel, initialized = false;
    function refresh() {
        field("hint").textContent = hints[value("experiment")];
        field("cache").hidden = field("gpu").disabled = field("ram").disabled = value("source") !== "model";
        field("ids").hidden = !field("exact").checked;
        field("text").hidden = field("exact").checked;
    }
    document.getElementById("open-benchmark").addEventListener("click", () => {
        if (!initialized) {
            initialized = true;
            if (!fileInput.files.length) field("source").value = "partial";
            for (const key of ["gpu", "ram"]) field(key).value = document.getElementById(key + "-weight-cache").value;
        }
        refresh();
        dialog.showModal();
    });
    fileInput.addEventListener("change", () => {
        field("source").value = fileInput.files.length ? "model" : "partial";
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
                    field("device").textContent = `${gpu} · ${weights} · ${precision} KV · ${bytes(budget.gpuLimit)} GPU · ${bytes(budget.ramLimit)} RAM · default up to ${rowLimit} rows`;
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
                status.textContent = error ?? `Complete. All ${report.total} turns finished.`;
                if (error && !report?.trials.length) field("settings").open = true;
            },
        });
    });
}
