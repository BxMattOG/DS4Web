import { randomUUID, timingSafeEqual } from "node:crypto";
import { gemmaModelId } from "./gemma4-weights.js";

const accepted = new Set(["model", "messages", "max_tokens", "max_completion_tokens", "temperature",
    "top_p", "min_p", "stream", "thinking"]);
const limit = 1024 * 1024;
const leaseMs = 15_000;

function completion(body) {
    const { model, messages, max_tokens, max_completion_tokens, temperature = 0, top_p = 1, min_p = 0.05,
        stream = false, thinking = false } = body;
    const maxTokens = max_completion_tokens ?? max_tokens ?? 64;
    if (model !== gemmaModelId || Object.keys(body).some((key) => !accepted.has(key)) ||
        !Array.isArray(messages) || messages.length < 1 || messages.length > 128 ||
        messages.some((m, i) => typeof m?.content !== "string" || m.content.includes("\0") ||
            Object.keys(m).some((key) => key !== "role" && key !== "content") ||
            !(["user", "assistant"].includes(m.role) || (!i && ["system", "developer"].includes(m.role)))) ||
        !messages.some((m) => m.role === "user") || !Number.isInteger(maxTokens) || maxTokens < 1 || maxTokens > 4096 ||
        !Number.isFinite(temperature) || temperature < 0 || temperature > 2 || typeof stream !== "boolean" ||
        typeof thinking !== "boolean" || !(typeof top_p === "number" && top_p > 0 && top_p <= 1) ||
        !(typeof min_p === "number" && min_p >= 0 && min_p <= 1)) {
        throw new Error("Use the Gemma model ID, text chat messages, and supported sampling fields.");
    }
    return { options: { messages, maxTokens, temperature, topP: top_p, minP: min_p, thinking }, stream };
}

async function readJson(request) {
    if (request.headers["content-type"]?.split(";")[0] !== "application/json") throw new Error("Expected application/json.");
    const chunks = [];
    let bytes = 0;
    for await (const chunk of request.iterator({ destroyOnReturn: false })) {
        bytes += chunk.length;
        if (bytes > limit) {
            request.resume();
            throw new Error("Request exceeds 1 MiB.");
        }
        chunks.push(chunk);
    }
    const body = JSON.parse(Buffer.concat(chunks).toString("utf-8"));
    if (!body || typeof body !== "object" || Array.isArray(body)) throw new Error("Expected a JSON object.");
    return body;
}

const headers = { "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff" };
function json(response, status, body) {
    response.writeHead(status, { ...headers, "Content-Type": "application/json; charset=utf-8" });
    response.end(JSON.stringify(body));
}
const apiError = (message) => ({ error: { message, type: "gemma_local_api_error" } });

export function createGemmaApi(token) {
    const secret = Buffer.from(`Bearer ${token}`);
    let tab, job;
    function chunk(value, finish_reason = null) {
        return { id: job.id, object: "chat.completion.chunk", created: job.created, model: gemmaModelId,
            choices: [{ index: 0, delta: value, finish_reason }] };
    }
    function sendChunk(payload) {
        if (!job) return;
        if (job.response.writableLength > limit) job.response.destroy();
        else job.response.write(`data: ${JSON.stringify(payload)}\n\n`);
    }
    function finish(error, result) {
        if (!job) return;
        const { id, created, response, stream, text } = job;
        if (stream) {
            sendChunk(error ? apiError(error) : chunk({}, result.reason === "eos" ? "stop" : "length"));
            response.end("data: [DONE]\n\n");
        } else if (error) json(response, 503, apiError(error));
        else json(response, 200, { id, created, object: "chat.completion", model: gemmaModelId,
            choices: [{ index: 0, message: { role: "assistant", content: text }, finish_reason: result.reason === "eos" ? "stop" : "length" }],
            usage: { prompt_tokens: result.promptTokens, completion_tokens: result.generated,
                total_tokens: result.promptTokens + result.generated } });
        job = undefined;
    }
    function expire() {
        const now = Date.now();
        if (tab && now - tab.seen > leaseMs) {
            finish("The browser inference tab disconnected.");
            tab = undefined;
        }
        if (job && now - job.started > 20 * 60_000) finish("Browser generation timed out.");
    }
    const timer = setInterval(expire, 1000);
    timer.unref();

    async function handle(path, request, response) {
        if (!["/v1/models", "/v1/chat/completions", "/gemma-worker/poll"].includes(path)) return false;
        const authorization = Buffer.from(request.headers.authorization ?? "");
        if (authorization.length !== secret.length || !timingSafeEqual(authorization, secret)) {
            json(response, 401, apiError("A valid local API bearer token is required."));
            return true;
        }
        const browser = path === "/gemma-worker/poll";
        const origin = request.headers.origin, local = `http://${request.headers.host}`;
        if ((origin && origin !== local) || (browser && origin !== local)) {
            json(response, 403, apiError("Use the local app on the same origin."));
            return true;
        }
        if (request.method !== (path === "/v1/models" ? "GET" : "POST")) {
            json(response, 405, apiError("Unsupported method."));
            return true;
        }
        if (path === "/v1/models") {
            json(response, 200, { object: "list", data: [{ id: gemmaModelId, object: "model", owned_by: "local" }] });
            return true;
        }
        try {
            const body = await readJson(request);
            expire();
            if (browser) {
                if (typeof body.tab !== "string" || !/^[0-9a-f-]{36}$/.test(body.tab) || typeof body.ready !== "boolean") {
                    throw new Error("Invalid browser lease.");
                }
                if (tab && tab.id !== body.tab) {
                    json(response, 409, apiError("A different browser tab already serves the API."));
                    return true;
                }
                if (body.close === true) {
                    finish("The browser API was disconnected.");
                    tab = undefined;
                    json(response, 200, {});
                    return true;
                }
                tab = { id: body.tab, seen: Date.now(), ready: body.ready };
                if (job && job.id === body.job && job.claimed) {
                    if (typeof body.text === "string" && body.text && job.text.length + body.text.length <= limit) {
                        job.text += body.text;
                        if (job.stream) sendChunk(chunk({ content: body.text }));
                    }
                    if (typeof body.error === "string" && body.error) finish(body.error.slice(0, 1024));
                    else if (body.result) {
                        const { promptTokens, generated, reason } = body.result;
                        if (!Number.isSafeInteger(promptTokens) || promptTokens < 1 || !Number.isSafeInteger(generated) ||
                            generated < 0 || !["eos", "length"].includes(reason)) throw new Error("Invalid browser generation result.");
                        finish(null, body.result);
                    }
                }
                if (job && !job.claimed && tab.ready) {
                    job.claimed = true;
                    json(response, 200, { job: job.id, options: job.options });
                } else json(response, 200, { active: Boolean(job && job.id === body.job) });
                return true;
            }
            const { options, stream } = completion(body);
            if (job) json(response, 429, apiError("The browser is already generating."));
            else if (!tab?.ready) json(response, 503, apiError("Select Gemma weights and connect the browser API tab first."));
            else {
                const id = `chatcmpl-${randomUUID()}`, started = Date.now();
                job = { id, created: Math.floor(started / 1000), started, options, stream, response, text: "", claimed: false };
                response.on("close", () => { if (job?.id === id) job = undefined; });
                if (stream) {
                    response.writeHead(200, { ...headers, "Content-Type": "text/event-stream; charset=utf-8" });
                    sendChunk(chunk({ role: "assistant" }));
                }
            }
        } catch (error) {
            if (!response.destroyed && !response.headersSent) json(response, 400, apiError(error.message));
        }
        return true;
    }
    return { handle, close() { clearInterval(timer); finish("The loopback API stopped."); } };
}
