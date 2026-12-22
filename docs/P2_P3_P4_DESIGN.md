# P2 / P3 / P4 designs: drafted together for one review

Status: **draft for review, no code written.** Drafted 2026-12-21 while P1 finished,
per the user's request to batch design work. P2 design review is waived by the user
for implementation and offline evaluation only; live P2 experiments, any P3 code and
any P4 code still need explicit approval. Original M1 remains FAIL.

## What P1 changes about the plan

Primary-stage evidence (5 alternating repetitions, 200 requests per run, 4 concurrent
unless noted, medians with run-level bootstrap 95% intervals; one Apple M5, Metal;
full table in `artifacts/phase2-p1/summary.md`):

| Configuration | TTFT p50 ms | TPOT p50 ms | Output tok/s |
|---|---:|---:|---:|
| Ours, sequential (concurrency 1) | 84–85 | 6.4 | 111 |
| Ours, 1 worker | 137–139 | 11.8–12.0 | 232–238 |
| Ours, 3 workers, round-robin | 95–97 | 6.7 | 388 |
| Ours, 3 workers, prefix-only / prefix-load | 63–64 | 5.9–6.0 | 455–471 |
| Upstream llama-server, 1 server | 22.5–23.1 | 4.2 | 783–796 |
| Upstream, 3 servers (dispatcher) | 29.7–30.4 | 4.9 | 628–635 |

Findings that constrain design:

1. **The dominant cost is inside the worker, not routing.** Even unloaded (sequential),
   our TTFT is ~3.7x a loaded upstream server. The best routing policy recovers
   ~33% versus round-robin but remains ~2.8x upstream-one.
2. **Multiple processes on one GPU do not add capacity.** Upstream-three is slower than
   upstream-one. Locally, "distributed" routing mainly shares one GPU.
3. ~~Warm and cold cells are indistinguishable~~ **Explained by the overlap sweep:**
   prefix caching cuts TTFT ~5x from 0 to 0.9 overlap; at 50% overlap a 200-request
   run warms its own cache within its first requests, so cold and warm cells match.

Recommendation: insert **P1.5, worker efficiency diagnosis**, before investing in P2
live evaluation. P2 can still be built and evaluated offline, but its expected
benefit is bounded by findings 1–2.

## P1.5: worker efficiency diagnosis (proposed, measurement only)

Hypotheses, each testable without numerical-contract changes (measurement and
instrumentation only; any fix that changes execution needs its own decision):

| # | Hypothesis | Test |
|---|---|---|
| H1 | Chunk-32 prefill splits a ~170-token prompt into ~6 sequential forward passes; upstream does one 128-batch pass | Per-request prefill step count and time from worker timing; compare with upstream `timings` |
| H2 | Scheduler tick / step overhead per decode token (12 ms vs 4.2 ms) | Instrument step wall time vs model eval time; idle gaps between steps |
| H3 | Gateway + gRPC + SSE hop overhead | Direct worker request vs via gateway, same prompt |
| H4 | Mixed prefill/decode batches slow decode for co-scheduled requests | TPOT at concurrency 1 vs 4 with prefill-heavy vs decode-heavy traces |
| H5 | Warm cache not hit (namespace/tenant mismatch, eviction, or hint granularity) | Reused-token counts per request from `x_cluster`; hit rate by cell |

Output: an attribution table (ms per request by component) and a ranked list of
fixes with which ones need a numerical decision (H1 and H4 fixes would).

## P2: calibrated TTFT-aware routing

Scope approved: implement and test as a **new policy** (`ttft-aware`); existing
policies unchanged. Offline replay evaluation only until live approval.

### Estimator

Predicted TTFT for worker *w* and request *r*:

`T(w,r) = net_w + queue_w + prefill_w(uncached_tokens(w,r)) + interference_w + margin_w`

- `uncached_tokens`: prompt tokens minus the longest prefix-hint match on *w*
  (existing 16-token hint granularity); conservative (assume miss) if hints stale.
- `prefill_w(n)`: per-worker EWMA of ms/token in length buckets (≤64, ≤256, ≤1024,
  >1024), alpha 0.2, prior from P1 sequential cells, minimum 8 samples before the
  learned rate replaces the prior, rates clamped to [0.25x, 4x] prior.
- `queue_w`: sum of reserved uncached tokens ahead × prefill rate + active decodes ×
  per-step decode interference (EWMA of TPOT inflation per active sequence).
- `margin_w`: k × EWMA absolute prediction error (k = 1), bounded.
- Observations: TTFT measured at the gateway at first token; queue time separated
  from execution using worker-reported `queue_ms` so queue delay is not learned twice.
  Failed/cancelled requests are censored: they release reservations but do not
  update rates.

### Reservations

- On selection, atomically reserve `(request_id, attempt, generation, uncached_tokens)`
  on *w*. Release on first token (prefill part), completion, cancellation, failed
  dispatch or retry. Reservations carry worker generation; a generation change drops
  them and resets rates to priors.
- Periodic reconciliation against worker-reported active counts; orphaned reservations
  expire after the request deadline.

### Safety and fairness

- Expired/stale summaries (older than 2 × heartbeat): fall back to least-loaded.
- Unhealthy/incompatible workers ineligible (existing health/fingerprint checks).
- Tenant admission limits and bounded queues unchanged; age escalation: a request
  waiting > 2 × predicted TTFT is routed by least-loaded regardless of locality.
- Bounded-cardinality metrics: predicted vs observed TTFT histogram per worker,
  fallback count, reservation leaks; decision explanation without prompt content.

### Tests

Unit: estimator math, priors/clamps, bucket selection, reservation lifecycle (all
release paths, generation change, double-release idempotence), stale fallback, age
escalation. Integration (fake backend): routing under skewed load, worker restart,
delayed summaries, failed dispatch with pre-output-only retry. Race detector on.

### Offline evaluation (approved now)

Replay P1 request traces with recorded per-request timings: prediction MAE and
p50/p95/p99 absolute error by prompt length and load; compare predicted choice with
the observed-fastest worker where counterfactuals exist. Clearly labeled: offline
replay cannot show live gains.

### Live evaluation (needs approval)

Every static policy plus upstream baselines, ≥5 alternating repetitions, crossover
and load stages, ablations removing locality, congestion, margin and online
calibration one at a time. Expected benefit is small given P1 finding 1.

## P3: SLO-aware chunk controller (design only; code blocked)

**Blocked by the serving contract:** changing chunk size changes physical batching
and therefore quantized logits. Requires a fresh numerical decision before any code.

Design sketch: choose prefill chunk per step from {16, 32, 64, 128} to keep decode
TPOT under the SLO for co-scheduled sequences while minimizing prefill latency;
hysteresis (change at most every N steps), fixed-32 fallback, per-request cap.

Numerical validation plan required before approval: re-run the P0.2 held-out
fixture set for each chunk size and for controller-driven mixed schedules; report
strict logits error, trajectory divergence and top-k margins exactly as P0.2 did;
decide whether the conditional contract extends to variable chunking. Note: H1 in
P1.5 may show a larger static chunk alone recovers most of the TTFT gap; that is
also a numerical change and falls under the same decision.

## P4: membership and expanded fault tests

Scope: make worker membership pluggable (static list today) without changing
retry semantics.

- Interface: `Membership` with `List()`, `Watch()`; implementations: static (current)
  and file-watched (local, reloadable). No external service dependency.
- Generation fencing: every worker registration has a monotonically increasing
  generation; gateway rejects results and summaries from stale generations.
- Retry remains pre-output only; post-first-token failures surface as stream errors.
- Fault tests (fake and real backends): worker kill before/after first token, worker
  restart with same address (generation change), membership removal mid-stream,
  delayed/stale summaries, duplicate registration, file-membership reload under load.
  Verify no duplicate execution and reservation cleanup (with P2).

## Update after fixes A and C (2026-12-22)

See IMPLEMENTATION_STATUS.md ("Fixed-worker P1 primary re-run") for the numbers.

- **P2's expected value shrinks.** The worker now reports a real `queue_ms`, and
  with the sleep gone, per-step cost is lower and less variable. The estimator still
  beats a naive median offline in every cell, but the absolute errors are now small
  (2–10 ms), so a live gain over least-loaded / prefix-load is likely modest. Live
  evaluation still needs approval and the same host gate as P1.
- **P3 is now the highest-value item.** The remaining three-worker gap against
  upstream is prefill: chunk 32 against upstream's batch 128. P1.5 measured chunk 128
  (plus no sleep) matching upstream at concurrency 1. This needs the numerical
  decision first (larger or adaptive chunks change the token schedule and must be
  checked against the conditional numerical contract).
- **P4 is done:** implementation, unit/API tests and 6/6 real-worker fault tests.

### Revised decisions requested

1. P3: open the numerical decision for chunk 128 (fixed) vs adaptive chunking?
2. P2 live campaign (about 150–200 runs, 3–4 h with cool-downs): approve, defer, or drop?

## Proposed order after review

1. P1 report (when runs finish).
2. P1.5 diagnosis (measurement only).
3. P2 implementation + tests + offline evaluation (approved scope).
4. P4 implementation + fault tests (needs approval).
5. One batched live campaign: P2 live + ablations (needs approval).
6. P3 only after a numerical decision.

## Decisions requested in one review

1. Approve P1.5 diagnosis (measurement only)?
2. Confirm P2 scope as above; approve live evaluation later or now?
3. Approve P4 implementation?
4. P3: open a numerical decision for variable/larger chunks, or defer?
