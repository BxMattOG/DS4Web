import { lstat, readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { freemem } from "node:os";
import { randomBytes } from "node:crypto";
import { createGemmaApi } from "./gemma4-api.mjs";

const args = process.argv.slice(2);
const port = Number(args.find((arg) => arg !== "--gemma-api") ?? 8767);
if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error("Specify a valid TCP port.");
const origin = `http://127.0.0.1:${port}`;
const types = { html: "text/html", js: "text/javascript", wgsl: "text/plain", json: "application/json", css: "text/css" };
const artwork = new Set(["terminal.png", "model-folder.png", "night-sky.png", "night-sky-small.png"]);
const token = args.includes("--gemma-api") ? randomBytes(24).toString("base64url") : null;
const gemmaApi = token ? createGemmaApi(token) : null;

const server = createServer(async (request, response) => {
    const send = (status, type, body) => {
        const contentType = type === "image/png" ? type : `${type}; charset=utf-8`;
        response.writeHead(status, { "Content-Type": contentType, "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff" });
        response.end(request.method === "HEAD" ? undefined : body);
    };
    if (![ `127.0.0.1:${port}`, `localhost:${port}` ].includes(request.headers.host)) {
        send(421, "text/plain", "Use the loopback URL.");
        return;
    }
    try {
        const path = new URL(request.url, origin).pathname;
        if (gemmaApi && await gemmaApi.handle(path, request, response)) return;
        if (request.method !== "GET" && request.method !== "HEAD") {
            send(405, "text/plain", "Only GET and HEAD are supported for static assets.");
            return;
        }
        if (path === "/ram-budget.json") {
            const site = request.headers["sec-fetch-site"];
            if (site && site !== "same-origin" && site !== "none") {
                send(403, "text/plain", "The memory probe is for the local app only.");
                return;
            }
            send(200, "application/json", JSON.stringify({ availableBytes: freemem() }));
            return;
        }
        const name = path === "/" ? "index.html" : path.slice(1);
        const suffix = /^[a-z0-9][a-z0-9-]*\.(html|js|wgsl|json|css)$/.exec(name)?.[1];
        const type = artwork.has(name) ? "image/png" : types[suffix];
        if (!type) {
            send(404, "text/plain", "Asset not found.");
            return;
        }
        const file = new URL(name, import.meta.url);
        if (!(await lstat(file)).isFile()) {
            send(404, "text/plain", "Asset not found.");
            return;
        }
        send(200, type, await readFile(file));
    } catch (error) {
        if (error.code === "ENOENT") send(404, "text/plain", "Asset not found.");
        else {
            console.error(error);
            send(500, "text/plain", "Could not serve the local app.");
        }
    }
});
server.on("close", () => gemmaApi?.close());
server.listen(port, "127.0.0.1", () => {
    console.log(`DS4 WebGPU with automatic RAM budgeting: ${origin}/`);
    if (token) console.log(`Gemma API: ${origin}/v1\nLocal bearer token: ${token}`);
});
