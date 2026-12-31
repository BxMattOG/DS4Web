import { setupGemmaBenchmark } from "./gemma4-benchmark-ui.js";
import { connectGemmaApi } from "./gemma4-api-client.js";
import { clearGemmaCheckpoint } from "./gemma4-kv.js";

const byId = (id) => document.getElementById(id);
const fileInput = byId("weights"), prompt = byId("prompt"), form = byId("generate"), send = byId("start-generation");
const conversation = byId("conversation"), log = byId("chat-log"), empty = byId("empty-chat");
const imageInput = byId("images"), audioInput = byId("gemma-audio"), videoInput = byId("gemma-video");
const mediaInputs = [imageInput, audioInput, videoInput];
const stopButtons = [byId("stop-generation"), byId("stop-diagnostic")];
const locked = document.querySelectorAll("[data-lock], [data-self-test]");
const result = byId("result"), diagnosticReply = byId("reply"), chatStatus = byId("chat-status");
const readyMessage = chatStatus.textContent;
const history = [];
let active, warmChat, disconnectApi, verifiedFiles, gemmaKvKey;

function releaseWarmChat() {
    warmChat?.worker.terminate();
    warmChat = null;
}

function brief(text) {
    if (chatStatus.textContent !== text) chatStatus.textContent = text;
}

function refreshControls() {
    const busy = Boolean(active), media = mediaInputs.flatMap((input) => [...input.files]);
    const expandable = media.length > 0;
    for (const control of locked) control.disabled = busy;
    send.disabled = busy || !fileInput.files.length || (!prompt.value.trim() && !expandable);
    send.hidden = Boolean(active?.generating);
    for (const stop of stopButtons) {
        stop.hidden = !send.hidden;
        stop.disabled = !send.hidden || active.controller.signal.aborted;
    }
    byId("new-chat").disabled = busy || (!log.childElementCount && !prompt.value && !expandable);
    byId("attachment-summary").hidden = !expandable;
    return media;
}

function refreshAttachments() {
    renderAttachments(byId("attachment-names"), refreshControls());
}

function renderAttachments(container, files) {
    container.replaceChildren(...files.map(({ name }) => {
        const badge = document.createElement("span");
        badge.textContent = name;
        return badge;
    }));
}

function clearAttachments() {
    for (const input of mediaInputs) input.value = "";
    refreshAttachments();
}

function refreshModel() {
    const files = [...fileInput.files], name = byId("model-name");
    name.textContent = files.length === 1 ? files[0].name : files.length ? `${files.length} model files selected` : "No model selected";
    name.title = files.map(({ name }) => name).join("\n");
    const action = byId("model-action");
    action.hidden = !files.length && !empty.hidden;
    action.querySelector("span").textContent = files.length ? "Change model" : "Choose model";
    action.title = name.title;
    for (const id of ["choose-model", "select-model", "drop-hint"]) byId(id).hidden = Boolean(files.length);
    byId("empty-title").textContent = files.length ? "Ready to chat" : "Load a local model";
    fileInput.setAttribute("aria-label", files.length ? "Change model weights" : "Choose model weights");
    byId("empty-hint").textContent = files.length ? "Send a message to start the conversation." :
        "Drop a GGUF file here, or select all parts of a split model.";
    brief(readyMessage);
    refreshControls();
}

function followConversation(update) {
    const nearBottom = conversation.scrollHeight - conversation.clientHeight - conversation.scrollTop < 48;
    update();
    if (nearBottom) conversation.scrollTop = conversation.scrollHeight;
}

function addMessage(role, text, files = []) {
    const item = document.createElement("li"), sender = document.createElement("span");
    const bubble = document.createElement("div"), output = document.createTextNode(text);
    const note = document.createElement("span");
    item.className = `message ${role}`;
    sender.className = "sender";
    sender.textContent = role === "user" ? "You" : "Assistant";
    bubble.className = "bubble";
    bubble.dir = "auto";
    bubble.append(output);
    note.className = "message-note";
    note.hidden = true;
    item.append(sender, bubble, note);
    if (files.length) {
        const attachments = document.createElement("div");
        attachments.className = "attachment-list";
        renderAttachments(attachments, files);
        item.append(attachments);
    }
    log.append(item);
    empty.hidden = true;
    log.hidden = false;
    return { output, note };
}

function updateResult(state, text) {
    result.dataset.state = state;
    result.textContent = text;
}

function run(request, hooks) {
    if (active) throw new Error("A WebGPU operation is already running.");
    const generating = Boolean(request.generation || request.generationSelfTest || request.benchmark);
    const controller = new AbortController(), { signal } = controller;
    const job = { controller, generating, worker: null, cancel };
    active = job;
    refreshControls();
    const output = document.createTextNode("");
    if (generating && !hooks?.chat && !request.benchmark) {
        diagnosticReply.replaceChildren(output);
        diagnosticReply.hidden = false;
    } else diagnosticReply.hidden = true;
    updateResult("running", generating ? "Starting WebGPU generation..." : "Running WebGPU probe...");
    brief(hooks?.chat ? "Preparing a reply..." : request.generation ? "Running a local API request..." : "Running diagnostics...");

    function finish(state, text, usage, warm = false) {
        if (active !== job) return;
        if (job.worker && job.worker === warmChat?.worker) {
            if (warm) {
                job.worker.onmessage = null;
                job.worker.onerror = ({ message }) => {
                    if (warmChat?.worker !== job.worker) return;
                    releaseWarmChat();
                    updateResult("fail", `Cached chat worker stopped: ${message || "WebGPU worker error."}`);
                    brief("The cached model was released.");
                };
            } else releaseWarmChat();
        } else job.worker?.terminate();
        active = null;
        updateResult(state, text);
        brief(state === "pass" ? (hooks?.chat ? "Reply complete." : "Operation complete.") :
            state === "stopped" ? "Stopped." : "Operation failed.");
        hooks?.finish(usage, state === "pass" ? undefined : text, state);
        refreshControls();
    }

    function cancel() {
        if (active !== job || signal.aborted) return;
        controller.abort();
        refreshControls();
        result.textContent = "Stopping after the current operation...";
        brief("Stopping...");
        job.worker?.postMessage({ cancel: true });
    }
    const stopped = (warm = false) => finish("stopped", request.benchmark ? "Benchmark stopped." : "Generation stopped.", undefined, warm);

    async function start() {
        try {
            const options = request.generation, transfers = [];
            const keepWarm = hooks?.chat && !options.imageFiles?.length && !options.audioFile && !options.videoFile;
            if (options?.gemmaDiskKv && verifiedFiles?.length === request.files.length &&
                request.files.every((file, i) => file === verifiedFiles[i])) options.gemmaKvKey = gemmaKvKey;
            if (options?.audioFile || options?.videoFile) {
                const { readGemmaAudioFile, readGemmaVideoFile } = await import("./gemma4-media-input.js");
                if (options.audioFile) {
                    brief("Decoding local audio...");
                    options.audioSamples = await readGemmaAudioFile(options.audioFile, signal);
                    transfers.push(options.audioSamples.buffer);
                    delete options.audioFile;
                }
                if (options.videoFile) {
                    brief("Opening local video...");
                    options.videoFrames = await readGemmaVideoFile(options.videoFile, signal, (i, total) => {
                        brief(`Sampling video frame ${i}/${total}...`);
                    });
                    transfers.push(...options.videoFrames.map(({ image }) => image.rgba.buffer));
                    delete options.videoFile;
                }
            }
            signal.throwIfAborted();
            const key = keepWarm ? [...request.files, options.weightCache.gpuGiB, options.weightCache.ramGiB,
                options.mistralMtp, options.gemmaAssistantFile, options.gemmaHalfKv] : [];
            const reuse = keepWarm && key.length === warmChat?.key.length && key.every((entry, i) => entry === warmChat.key[i]);
            if (!reuse) releaseWarmChat();
            const worker = reuse ? warmChat.worker : new Worker("./probe-worker.js", { type: "module" });
            if (keepWarm && !reuse) warmChat = { worker, key };
            job.worker = worker;
            worker.onmessage = ({ data }) => {
                if (active !== job) return;
                if (request.benchmark && !signal.aborted) hooks.benchmark(data);
                if (data.benchmarkHeader || data.benchmarkTrial) return;
                if (data.gemmaKvKey) {
                    verifiedFiles = request.files;
                    gemmaKvKey = data.gemmaKvKey;
                } else if (data.text !== undefined) {
                    if (!hooks?.chat) output.appendData(data.text);
                    hooks?.text(data.text);
                    if (hooks?.chat && !signal.aborted) brief("Writing reply...");
                } else if (data.progress) {
                    if (!signal.aborted) {
                        result.textContent = data.progress;
                        if (hooks?.chat && /^Prompt/.test(data.progress)) brief("Reading the conversation...");
                    }
                } else if (data.stopped || signal.aborted) {
                    stopped(data.warm);
                } else if (data.ok) {
                    finish("pass", [`${request.generation ? "Complete" : "PASS"} (${data.adapter})`, ...data.reports].join("\n"),
                        data.usage, data.warm);
                } else {
                    finish("fail", `FAIL: ${data.message}`);
                }
            };
            worker.onerror = ({ message }) => {
                if (signal.aborted) stopped();
                else finish("fail", `FAIL: ${message || "Could not start the WebGPU worker. Serve this folder over localhost or HTTPS."}`);
            };
            worker.postMessage(keepWarm ? { ...request, keepWarm: true, ...(reuse ? { files: undefined } : {}) } : request, transfers);
        } catch (error) {
            if (signal.aborted) stopped();
            else finish("fail", `FAIL: ${error.message}`);
        }
    }
    void start();
    return cancel;
}

function gemmaOptions() {
    const limit = (id) => byId(id).value === "" ? null : byId(id).valueAsNumber;
    return {
        gemmaAssistantFile: byId("gemma-assistant").files[0],
        gemmaHalfKv: byId("gemma-half-kv").checked,
        gemmaFourQuery: byId("gemma-four-query").checked,
        gemmaWidePrefill: byId("gemma-wide-prefill").checked,
        gemmaPagedFusion: byId("gemma-paged-fusion").checked,
        gemmaDiskKv: byId("gemma-kv").checked,
        gemmaPrefixKv: byId("gemma-prefix-kv").checked,
        weightCache: { gpuGiB: limit("gpu-weight-cache"), ramGiB: limit("ram-weight-cache") },
    };
}

function validSettings() {
    const field = byId("settings").querySelector("input:invalid");
    if (!field) return true;
    const panel = field.closest("details");
    if (panel) panel.open = true;
    if (!byId("settings").open) byId("settings").showModal();
    field.reportValidity();
    return false;
}

const theme = byId("theme-picker");
const root = document.documentElement;
const styles = theme.querySelectorAll("[data-style]");
const modes = theme.querySelectorAll("[data-mode]");
const sidebar = byId("workspace"), openSidebar = byId("open-sidebar"), closeSidebar = byId("close-sidebar");
const themeButton = theme.querySelector("summary");
const supportsDrawer = "popover" in sidebar && "popoverTargetElement" in openSidebar;
const phone = matchMedia("(max-width: 760px)");

function applyLayout() {
    const modern = root.dataset.style === "chatgpt";
    themeButton.setAttribute("aria-label", modern ? "Appearance" : "Change theme");
    prompt.placeholder = modern ? "Ask anything" : "Type a message…";
    // On narrow screens the native popover handles Escape and outside clicks.
    const drawer = modern && phone.matches;
    if (supportsDrawer) {
        closeSidebar.autofocus = drawer;
        sidebar.popover = drawer ? "auto" : null;
        openSidebar.popoverTargetElement = drawer ? sidebar : null;
    }
    sidebar.hidden = drawer && !supportsDrawer;
    theme.open = false;
}
applyLayout();
phone.addEventListener("change", applyLayout);
openSidebar.addEventListener("click", () => {
    if (sidebar.popover) return;
    sidebar.hidden = false;
    closeSidebar.focus();
});
function hideSidebar() {
    if (sidebar.popover) sidebar.hidePopover();
    else sidebar.hidden = true;
    openSidebar.focus();
}
closeSidebar.addEventListener("click", hideSidebar);
sidebar.addEventListener("beforetoggle", (event) => {
    if (event.target === sidebar && event.newState === "closed") theme.open = false;
});
sidebar.addEventListener("click", (event) => {
    if (!phone.matches || root.dataset.style !== "chatgpt") return;
    if (event.target.closest("[data-open], [data-benchmark], #new-chat")) hideSidebar();
}, true);

function markTheme() {
    for (const button of modes) button.setAttribute("aria-pressed", String(button.dataset.mode === root.dataset.preference));
    for (const button of styles) button.setAttribute("aria-pressed", String(button.dataset.style === root.dataset.style));
}
markTheme();
function closeTheme() {
    theme.open = false;
    const collapsed = sidebar.hidden || (sidebar.popover && !sidebar.matches(":popover-open"));
    (collapsed ? openSidebar : themeButton).focus();
}
for (const button of styles) button.addEventListener("click", () => {
    followConversation(() => {
        root.dataset.style = button.dataset.style;
        try { localStorage.setItem("ds4web-style", button.dataset.style); } catch {}
        applyLayout();
    });
    markTheme();
    closeTheme();
});
for (const button of modes) button.addEventListener("click", () => {
    root.dataset.preference = button.dataset.mode;
    try { localStorage.setItem("ds4web-theme", button.dataset.mode); } catch {}
    document.dispatchEvent(new Event("ds4theme"));
    markTheme();
    closeTheme();
});
document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && theme.open) {
        event.preventDefault();
        closeTheme();
    }
});
for (const event of ["pointerdown", "focusin"]) document.addEventListener(event, ({ target }) => {
    if (!theme.contains(target)) theme.open = false;
});
const gpu = byId("gpu-status");
gpu.textContent = navigator.gpu ? "WebGPU detected" : "WebGPU unavailable";
gpu.classList.toggle("unavailable", !navigator.gpu);

for (const button of [byId("choose-model"), byId("select-model"), byId("model-action")]) {
    button.addEventListener("click", () => fileInput.click());
}
// File picks and drops use the same change handlers, including cache invalidation.
const chat = conversation.closest(".chat");
function dropRegion() {
    return root.dataset.style === "chatgpt" ? chat : conversation;
}
function canDrop() {
    return !active && !empty.hidden && !document.querySelector("dialog[open]");
}
document.addEventListener("dragover", (event) => {
    if (!event.dataTransfer.types.includes("Files") || event.target.matches('input[type="file"]')) return;
    event.preventDefault();
    const region = dropRegion(), allowed = canDrop() && region.contains(event.target);
    event.dataTransfer.dropEffect = allowed ? "copy" : "none";
    region.classList.toggle("drop-target", allowed);
});
chat.addEventListener("dragleave", (event) => {
    const region = dropRegion();
    if (!region.contains(event.relatedTarget)) region.classList.remove("drop-target");
});
document.addEventListener("drop", (event) => {
    const region = dropRegion();
    region.classList.remove("drop-target");
    const { files } = event.dataTransfer;
    if (!files.length || event.target.matches('input[type="file"]')) return;
    event.preventDefault();
    if (!canDrop() || !region.contains(event.target)) return;
    if (![...files].every((file) => /\.(gguf|part[12])$/i.test(file.name))) {
        brief("Drop GGUF model files here. Use Attach for images, audio or video.");
        return;
    }
    fileInput.files = files;
    fileInput.dispatchEvent(new Event("change", { bubbles: true }));
});

for (const button of document.querySelectorAll("[data-open]")) button.addEventListener("click", () => byId(button.dataset.open).showModal());
for (const button of document.querySelectorAll("[data-close]")) button.addEventListener("click", () => button.closest("dialog").close());
for (const stop of stopButtons) stop.addEventListener("click", () => active?.cancel());
for (const input of mediaInputs) input.addEventListener("change", refreshAttachments);
fileInput.addEventListener("change", () => {
    releaseWarmChat();
    verifiedFiles = gemmaKvKey = null;
    refreshModel();
    if (fileInput.files.length) prompt.focus();
});
for (const id of ["gpu-weight-cache", "ram-weight-cache", "mistral-mtp", "gemma-assistant", "gemma-half-kv"]) {
    byId(id).addEventListener("change", releaseWarmChat);
}
for (const id of ["gemma-reply-kv", "gemma-paged-fusion", "gemma-four-query"]) {
    byId(id).addEventListener("change", () => warmChat?.worker.postMessage({ resetChat: true }));
}
function updateCheckpointOptions() {
    byId("gemma-prefix-kv").disabled = !byId("gemma-kv").checked;
}
byId("gemma-kv").addEventListener("change", updateCheckpointOptions);
updateCheckpointOptions();
prompt.addEventListener("input", refreshControls);
prompt.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
    event.preventDefault();
    if (!send.disabled) form.requestSubmit(send);
});
byId("clear-attachments").addEventListener("click", clearAttachments);
byId("new-chat").addEventListener("click", () => {
    warmChat?.worker.postMessage({ resetChat: true });
    history.length = 0;
    log.replaceChildren();
    log.hidden = true;
    empty.hidden = false;
    prompt.value = "";
    clearAttachments();
    refreshModel();
    prompt.focus();
});

form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (send.disabled || !validSettings()) return;
    const content = prompt.value, files = [...fileInput.files];
    const images = [...imageInput.files], audioFile = audioInput.files[0], videoFile = videoInput.files[0];
    const system = byId("system").value, turn = { role: "user", content };
    const messages = [...(system.trim() ? [{ role: "system", content: system }] : []), ...history, turn];
    addMessage("user", content, [...images, audioFile, videoFile].filter(Boolean));
    const { output, note } = addMessage("assistant", "");
    note.textContent = "Preparing a reply...";
    note.hidden = false;
    prompt.value = "";
    prompt.focus();
    conversation.scrollTop = conversation.scrollHeight;
    run({ files, generation: {
        messages, imageFiles: images, visionFile: byId("vision-weights").files[0], audioFile, videoFile,
        maxTokens: byId("max-tokens").valueAsNumber, temperature: byId("temperature").valueAsNumber,
        thinking: byId("thinking").checked, thinkLevel: byId("think-level").valueAsNumber,
        mistralEffort: byId("mistral-effort").value, mistralMtp: byId("mistral-mtp").checked,
        gemmaReplyKv: byId("gemma-reply-kv").value,
        ...gemmaOptions(),
    } }, {
        chat: true,
        text(text) {
            followConversation(() => {
                output.appendData(text);
                if (output.data) note.hidden = true;
            });
        },
        finish(_usage, error, state) {
            if (state === "pass" && output.data.trim()) {
                history.push(turn, { role: "assistant", content: output.data });
                clearAttachments();
                return;
            }
            if (!prompt.value) prompt.value = content;
            followConversation(() => {
                note.dataset.state = state;
                note.textContent = state === "stopped" ? "Stopped. This turn won't be included in the next message." :
                    error || "The model stopped without a reply.";
                note.hidden = false;
            });
            if (state === "pass") brief("The model stopped without a reply.");
        },
    });
});

for (const button of document.querySelectorAll("[data-self-test]")) {
    button.addEventListener("click", () => {
        const test = button.dataset.selfTest;
        run(test === "kernel" ? {} : test === "layer" ? { layer: true } : { generationSelfTest: test === "flash" ? true : test });
    });
}

function diagnosticFile() {
    if (fileInput.files.length === 1) return fileInput.files[0];
    updateResult("fail", "Select one local GGUF file for a diagnostic. Split files are supported for chat.");
    return null;
}
byId("run-layer-file").addEventListener("click", () => {
    const file = diagnosticFile();
    if (file) run({ layer: true, file });
});
byId("local-test").addEventListener("submit", (event) => {
    event.preventDefault();
    if (active) return;
    const file = diagnosticFile();
    if (file) run({ file, name: byId("tensor-name").value.trim() });
});
byId("clear-gemma-kv").addEventListener("click", async () => {
    try {
        await clearGemmaCheckpoint();
        updateResult("pass", "Gemma disk checkpoint cleared.");
    } catch (error) {
        updateResult("fail", `Could not clear the Gemma disk checkpoint: ${error.message}`);
    }
});

const apiButton = byId("gemma-api-toggle"), apiStatus = byId("gemma-api-status");
apiButton.addEventListener("click", () => {
    if (disconnectApi) {
        apiButton.disabled = true;
        disconnectApi();
        return;
    }
    if (!fileInput.files.length) {
        apiStatus.textContent = "Choose local Gemma weights before connecting the API.";
        return;
    }
    const tokenField = byId("gemma-api-token"), token = tokenField.value.trim();
    if (!token) {
        apiStatus.textContent = "Enter the bearer token printed by the local server.";
        tokenField.focus();
        return;
    }
    tokenField.value = "";
    const files = [...fileInput.files], options = gemmaOptions();
    apiButton.textContent = "Disconnect local API";
    disconnectApi = connectGemmaApi(token, {
        ready: () => !active,
        run(generationOptions, hooks) {
            if (active) {
                hooks.finish(undefined, "The tab is running another WebGPU operation.");
                return () => {};
            }
            return run({ files, generation: { ...generationOptions, ...options, gemmaOnly: true } }, hooks);
        },
        status(text, disconnected) {
            apiStatus.textContent = text;
            if (disconnected) {
                disconnectApi = null;
                apiButton.disabled = false;
                apiButton.textContent = "Connect local API";
            }
        },
    });
});

setupGemmaBenchmark(run, fileInput);
refreshModel();
refreshAttachments();
