# API

Public address defaults to `127.0.0.1:8080`. This is a text-only, greedy subset of the OpenAI chat API.

```
POST /v1/chat/completions
Content-Type: application/json
X-Tenant-ID: default
X-Timeout-Ms: 30000

{"model":"cluster-model","messages":[{"role":"user","content":"Hello"}],"max_tokens":16,"stream":true,"temperature":0}
```

Required: model, 1–128 messages, max_tokens. Each message has role `system`, `user`, or `assistant`, and nonempty UTF-8 content. Optional stream defaults false. Only temperature 0 is supported. Unknown fields, sampling options, tools, multimodal values, extra JSON values and bodies above 64 KiB are rejected. The worker validates the actual template/tokenized context budget. max_tokens is an upper bound, not a promise: EOS can end generation early.

Non-streaming returns `chat.completion`, assistant message, finish reason (`stop` or `length`) and prompt/completion/total usage. `X-Reused-Tokens` and `X-Queue-Ms` expose measured worker values. `X-Request-ID` identifies the request.

Streaming uses `data: {JSON}\n\n`, `chat.completion.chunk`, content deltas and a terminal finish reason, followed by `data: [DONE]\n\n` only on success. The terminal chunk includes usage and the local extension `x_cluster: {reused_tokens, queue_ms}`. Token pieces may split UTF-8 characters; the gateway buffers only incomplete UTF-8 tails before emitting valid JSON strings. An error after output begins is `data: {"error":{"code":"stream_interrupted",...}}`; there is no `[DONE]`. A client must regard EOF without `[DONE]` as incomplete, even if the error event cannot be delivered.

Errors have `error.type`, `error.code`, `error.message`. Invalid requests: 400; incompatible worker: 409 internally; overload: 429 with Retry-After; unavailable: 503; deadline: 504; broken worker protocol/stream before output: 502. Disconnects cancel upstream HTTP and reclaim sequences. Deadline is relative to gateway admission and includes queue, tokenization and execution; large synchronous backend calls may delay cancellation.

- `GET /v1/models`: one configured model.
- `GET /healthz`: gateway process alive.
- `GET /readyz`: at least one healthy compatible worker.
- `GET /metrics`: Prometheus text counters and queue gauges.

Internal worker defaults to `127.0.0.1:9001`:

- `GET /healthz`: generation, fingerprint, readiness, queue/load/capacity and up to 256 namespace-scoped prefix hashes.
- `GET /readyz`, `GET /metrics`.
- `POST /tokenize`: `{messages:[...]}` → `{tokens:[...], fingerprint}`.
- `POST /generate`: see `proto/internal.schema.json`; SSE token/done/error events, usage and queue time. `text_hex` encodes exact token bytes without premature UTF-8 decoding.
- `POST /drain`: stop new admission; existing pending and active requests continue. Use SIGTERM to impose the five-second drain deadline and exit.

These internal endpoints have no authentication and are only supported on trusted localhost/private development networks. Do not publish them to the Internet. Request and attempt IDs are diagnostic; v1 does not maintain an idempotency registry. A pre-output retry can duplicate compute, but never output from two generations.
