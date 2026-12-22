export function connectGemmaApi(token, { ready, run, status }) {
    const tab = crypto.randomUUID();
    let closed = false, timer, active;
    const request = (body) => fetch("./gemma-worker/poll", {
        method: "POST", credentials: "omit", cache: "no-store", signal: AbortSignal.timeout(5000),
        headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
        body: JSON.stringify({ tab, ...body }),
    });
    async function disconnect(notify) {
        closed = true;
        clearTimeout(timer);
        active?.cancel?.();
        if (notify) {
            try {
                const response = await request({ close: true, ready: false });
                if (!response.ok) throw new Error(`HTTP ${response.status}.`);
            } catch (error) {
                status(`Disconnected locally; server lease will expire (${error.message}).`, true);
                return;
            }
            status("Local API disconnected.", true);
        }
    }
    async function poll() {
        if (closed) return;
        try {
            const sent = active;
            const snapshot = sent ? { job: sent.id, text: sent.text, result: sent.result, error: sent.error } : {};
            if (sent) sent.text = "";
            const response = await request({ ready: ready() && (!sent || Boolean(sent.result || sent.error)), ...snapshot });
            if (!response.ok) {
                const body = await response.json().catch(() => null);
                throw new Error(body?.error?.message ?? "Start the loopback server with --gemma-api.");
            }
            const next = await response.json();
            if (closed) return;
            if (sent && !next.active) {
                if (!sent.result && !sent.error) sent.cancel();
                active = undefined;
            }
            if (next.job) {
                const job = { id: next.job, text: "" };
                active = job;
                job.cancel = run(next.options, {
                    text(fragment) { job.text += fragment; },
                    finish(result, error) { job.result = result; job.error = error; },
                });
            }
            status(active ? "Local API is generating in this tab." : "Local API connected. Keep this tab open.");
            timer = setTimeout(poll, 600);
        } catch (error) {
            if (!closed) {
                await disconnect(false);
                status(`Local API stopped: ${error.message}`, true);
            }
        }
    }
    void poll();
    return () => void disconnect(true);
}
