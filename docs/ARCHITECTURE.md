# Architecture

Implements the supplied **Distributed LLM Serving Cluster – Architecture and execution specification**, Suchir Vatti, Winter 2026–Summer 2027 (11 pages). The PDF is a design proposal, not evidence that its performance targets have been achieved. Its example routing times are not measurements.

```mermaid
flowchart LR
  Client -->|chat HTTP / SSE| Gateway[Go gateway: validation, admission, deadlines]
  Gateway --> Tokenizer[Shared tokenizer endpoint on compatible worker]
  Gateway --> Router[Health + prefix/load cost]
  Router --> A[C++ worker A]
  Router --> B[C++ worker B]
  Router --> C[C++ worker C]
  A --> Scheduler[Single owner scheduler]
  Scheduler --> Backend[Fake / reference / llama.cpp]
  Backend --> Cache[Backend-specific KV ownership]
  A -. summaries .-> Router
  B -. summaries .-> Router
  C -. summaries .-> Router
  Metrics[Prometheus] -. scrape .-> Gateway
  Metrics -. scrape .-> A
```

## Ownership and concurrency

Each worker has one scheduler thread owning all sequence, cache and backend execution mutations. HTTP handlers enqueue requests under a mutex and read per-request bounded event queues. Cancellation is atomic. The model tokenizer and template are immutable and callable concurrently; no execution context is touched by tokenization. Snapshot publication copies cache metadata under a separate mutex. Go router state and tenant accounting have independent mutexes; counters use atomics.

The request loop is QUEUED → PREFILL → DECODE → FINISHED, with cancellation/failure terminal paths. The final prompt token produces the first output; only subsequent iterations feed sampled tokens back. At each tick decode gets one token per sequence, then rotating prefill chunks fill the remaining budget. `budget >= slots` is required. New admissions replace completed sequences on the next tick. Continuous batching means the batch composition can change every iteration, rather than waiting for all requests in a static batch to finish.

Cancellation and deadline cleanup occurs before execution. A backend call itself is synchronous and non-preemptible; deadlines can overshoot by one backend invocation. Slow consumers cannot block the scheduler: 64 queued events cause cancellation. HTTP streams are capped at 12 per worker, leaving four of sixteen HTTP threads for control and tokenization under ordinary generation traffic. The HTTP task queue is also bounded at 64; this is not a dedicated control-plane server and hostile tokenizer traffic can still starve health probes.

## Capacity and admission

Default limits: 8 sequences, 32 scheduler queue entries, 2,048 tokens per sequence including output, 128 batch tokens, 32-token prefill chunks. Reserve a full context per active slot, not an optimistic measured prefix saving. llama.cpp has `(slots+4)*context` KV capacity, including four saved prompt sequences. The reference pool has the corresponding number of 16-token physical blocks. Queue requests retain bounded input tokens but do not allocate KV until admitted. Metadata is bounded by pool capacity and context length; the reference prefix key storage is O(blocks × context), not a compact production hash trie.

Gateway admission has 24 execution slots and 16 waiting slots. A trust-domain header limits each tenant to eight admitted requests, including waiters. Tenant accounting is deleted when idle. This is an unauthenticated localhost demonstrator: clients can choose a tenant header; it is not an authorization boundary until an authenticating proxy assigns trusted identities.

## Backends

| Backend | Execution | KV ownership | Prefix reuse |
|---|---|---|---|
| fake | Deterministic position-based output, reference KV mechanics | Owned CPU physical blocks | Full immutable blocks |
| reference | Fixed-weight 8-dimensional single-head decoder, residual/RMSNorm/FFN/readout | Owned CPU physical blocks | Full immutable blocks |
| llama | Pinned SmolLM2 135M GGUF, greedy logits | llama.cpp internal memory | `llama_memory_seq_cp`, at most four saved prompts |

The reference decoder is a small numerical correctness model, not a pretrained language model or a performance representative of GPU inference. Its single layer stores K/V projected from token/position inputs; attention traverses physical block IDs, with causal visibility determined by the append position. It validates paging and sharing independently of llama.cpp. It does not implement a custom Metal paged-attention kernel.

Full blocks have a cache reference plus active sequence references. Partial blocks are private. Allocation takes a free block or the least-recently-used cache-only block. Cache hits compare complete tokens and namespace even when hashes collide. Hash state incorporates the preceding token stream (incremental FNV-1a); the root namespace includes the model identity and tenant. Only successful batches publish blocks. A full prompt hit leaves at least its final token unevaluated to reconstruct valid logits; the reference backend conservatively replays its final block at an exact boundary.

The llama adapter uses the pinned public legacy `llama_batch` interface because it exposes explicit per-token logits indexing. These calls are deprecated but still present in the pinned revision; migrating to its new opaque batch API requires another API audit. Greedy logits are copied to a sampled token before the next backend call. Cached sequence copying shares llama-owned memory; no reference block table controls it. Any nonzero decode result quarantines the context and takes the worker out of readiness; recovery requires process restart. It never continues generation from uncertain state.

Phase 2 adds a separate correctness path: `upstream_chunk_repro` (minimal pair)
and `numerical_repro` (matrix) link directly to upstream `llama`, without the
cluster library or adapter. They isolate upstream execution from serving logic;
they do not change worker runtime settings. See [P0 findings](PHASE2_P0_REPORT.md).

## Tokenization and routing

The gateway requests token IDs from a healthy compatible worker's `/tokenize` endpoint. This worker applies the pinned model template and tokenizer (including its conditional default system message); fake/reference use ChatML-like text and a byte tokenizer. The router then computes identical 16-token prefix hashes and forwards token IDs, fingerprint, tenant, output bound, request ID, attempt number and remaining timeout. No raw prompts appear in health summaries or ordinary logs.

Static discovery probes every second, with 500 ms timeout and three failures before removal. Summaries expire after three seconds; health leases expire after six. A process restart changes the random generation ID and replaces all old metadata. A changed response generation is rejected before forwarding output. Hints are capped at 256 entries. The worker validates actual reuse; stale hints affect latency only.

Four policies: round robin, least loaded, prefix-only, prefix-load. Prefix-load uses queue estimate + unmatched tokens / configured prefill rate + capped load penalty, with an additional capacity-pressure penalty. Initial rate 2 tokens/ms and penalty 5 ms are uncalibrated defaults. Load includes worker active/queued observations and gateway in-flight reservations (conservatively double-counting some work). Missing/expired hints are conservative; if any eligible metadata is stale, all candidates use least-load scores. Tie-breaking is deterministic. The unit test reproduces the PDF's 110-token example: a busy 80-token hit loses to a lightly loaded 32-token hit.

## Deliberate deviations and unfinished work

- JSON/SSE internal protocol instead of generated protobuf; `proto/internal.schema.json` specifies the shape.
- One shared worker tokenizer call adds a network hop; there is no gateway tokenizer library.
- Summary selection is bounded but not optimized by popularity; queue delay is a heuristic (`queued × 5 ms`), not online service-time calibration.
- Timing records include queue, TTFT and TPOT; separate server prefill/decode histograms remain unfinished.
- Static membership only; no etcd, TLS, distributed KV replication, authenticated tenants, or cross-host availability claim.
- Greedy generation only. Context eviction/preemption is intentionally absent.
- The initial release implements the pinned SmolLM2 embedded template. The legacy C template helper recognizes ChatML but skips its Jinja default-system branch; the adapter explicitly adds that branch and rejects other model templates. Changing tokenization, RoPE or adapters requires a new fingerprint; these options are not exposed.
