# Gemma loopback API

The optional API accepts a subset of text chat completions. A browser tab runs the model. The Node process authenticates clients and relays requests and generated text.

## Connect a tab

1. From the repository root run `npm start -- --gemma-api`. To select a different port, use `npm start -- 9000 --gemma-api` and update the URLs below.
2. Open [the local app](http://127.0.0.1:8767/) and choose Gemma 4 12B Unified language weights. Set any desired weight cache, assistant and disk KV options before connecting.
3. Open **Diagnostics → Gemma loopback API**. Paste the bearer token printed by the server, choose **Connect local API** and leave this tab open. Reconnect after changing the selected files or cache options.
4. In a separate Bash terminal, read the same token without putting it in your shell history.

```bash
read -rsp 'Local bearer token: ' DS4_TOKEN
echo
curl -sS http://127.0.0.1:8767/v1/models \
  -H "Authorization: Bearer $DS4_TOKEN"

curl -sS http://127.0.0.1:8767/v1/chat/completions \
  -H "Authorization: Bearer $DS4_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma-4-12b-it","messages":[{"role":"user","content":"Write a haiku about rain."}],"max_tokens":64,"temperature":0}'
unset DS4_TOKEN
```

The models endpoint lists the configured model ID even when no browser tab is ready. A successful completion returns `choices[0].message.content`, a finish reason and token usage. For server-sent events add `"stream":true` to the JSON and `-N` to curl. Read `choices[0].delta.content` when present, check for streamed errors and stop at `[DONE]`. The initial role event can arrive before inference starts.

## Request limits

| Field | Accepted values |
| --- | --- |
| `model` | `gemma-4-12b-it` |
| `messages` | 1–128 objects with only `role` and string `content`. An optional first `system` or `developer` message, then `user` and `assistant` messages. Include at least one user message. |
| `max_completion_tokens` or `max_tokens` | Integer 1–4096, default 64. The former takes precedence. |
| `temperature` | 0–2, default 0 |
| `top_p`, `min_p` | Top-p in (0, 1], default 1. Min-p in [0, 1], default 0.05. |
| `thinking`, `stream` | Booleans, both default to false |

The request body limit is 1 MiB. Unsupported fields, tool calls and media are rejected. Send the conversation history on each request. The API does not append to the chat transcript.

Only one tab and one job can be active. A bad bearer token returns 401, a conflicting tab 409, a concurrent completion 429 and an unavailable tab 503. The tab polls every 600 ms and its lease expires after 15 seconds without contact. Background tab throttling can interrupt requests.

Use **Disconnect local API** to release the tab. Stop the server to invalidate the token. Keep the server on loopback and keep tokens, prompts and generated content out of issue reports. The browser displays the latest API output in Diagnostics.

[Implementation](../gemma4-api.mjs) · [Browser bridge](../gemma4-api-client.js) · [Back to DS4Web](../README.md)
