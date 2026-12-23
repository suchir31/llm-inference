# P1 report: fixed-configuration Metal baselines

Status: **P1 measurement complete (reduced in secondary stages); performance results
only.** Original M1 numerical acceptance remains FAIL; these runs operate under the
approved conditional experimental contract. No release, improvement or
schedule-invariance claim is made.

## Setup

**Retained prompts: 4** (all results on this Mac use 4 retained prompts per worker; the `--retained` flag exists, R = 8 not accepted, cause not established: [RETAINED_PROMPTS.md](RETAINED_PROMPTS.md)). **llama-server rows used `--cache-ram 0`** (its RAM prompt cache off; the pinned default is 8192 MiB), so its reuse was idle-slot only.

- One Apple M5 MacBook Air (16 GiB), native Metal, SmolLM2-135M Q4 GGUF, greedy,
  32 output tokens unless the workload varies it. Worker envelope from the serving
  contract: 8 slots × 2,048 tokens, batch/microbatch 128, prefill chunk 32, 4
  threads, GPU layers 99.
- Upstream baseline: same pinned `llama.cpp` built with Metal (`build-baseline-metal`),
  matched slots/context/batch/threads/GPU layers, RAM prompt cache off, native slot
  reuse on; three servers behind a measured pass-through dispatcher (forward overhead
  ≤0.22 ms). Prompt rendering, token IDs and usage counts verified equal (32/32).
- Seeded traces (`bench/p1_workloads.py`), 200 requests per run, alternating cell order
  per repetition, per-cell host gate before and after each run. Statistics: median
  across runs with a run-level bootstrap 95% interval (runs are the unit, not tokens).
- Host-gate amendments, all decided before or independent of latency results and
  recorded in `IMPLEMENTATION_STATUS.md`: absolute swap limit replaced by swap growth/
  swapouts (pre-data); three-worker free-memory budget 6→4 GiB from measured footprint
  (peak 2.29 GiB, zero swap growth); free-memory budget applied pre-start only.

## Completeness

| Stage | Planned | Valid | Invalid (host) | Skipped | Note |
|---|---:|---:|---:|---:|---|
| Primary | 80 | 77 | 2 | 1 | 3 cells have 4 repetitions |
| Overlap sweep | 100 | 63 | 36 | 1 | most cells 3–4 repetitions |
| Load sweep | 90 | 74 | 16 | 0 | most cells 4–5 repetitions |
| Workload variants | 70 | 22 | 13 | 0 (35 not run) | 1–3 repetitions: **indicative only** |

Stopped by user decision after the primary answer was settled. Invalid runs (mostly
background-CPU spikes, one thermal warning, one external `tar` burst) are retained
on disk and excluded. Cells with fewer than five valid runs are marked ⚠ in
`artifacts/phase2-p1/summary.md`.

## Primary results (4 concurrent unless noted; 5 repetitions except ⚠)

| Configuration | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | Output tok/s |
|---|---|---|---|---|
| Ours, sequential (concurrency 1) | 84.4–85.3 | 101–103 | 6.4 | 111 |
| Ours, 1 worker | 137–139 | 208–211 | 11.8–12.0 | 232–238 |
| Ours, 3 workers, round-robin | 95–97 | 132–134 | 6.7 | 388 |
| Ours, 3 workers, least-loaded | 71 | 130 | 6.1 | 429–434 |
| Ours, 3 workers, prefix-only | 64 | 95–128 | 5.9–6.0 | 456–471 |
| Ours, 3 workers, prefix-load | 63–64 | 109–128 | 5.9–6.0 | 460–470 |
| Upstream, 1 server | 22.5–23.1 | 58–124 | 4.2 | 783–796 |
| Upstream, 3 servers | 29.7–30.4 | 61–67 | 4.9 | 628–635 |

Ranges are the cold and warm medians; intervals are in `summary.md` and are tight
(e.g. ours-one 137.7–141.3 ms, upstream-one 22.3–23.2 ms cold).

**Upstream `llama-server` is faster in every primary comparison.** Ours with one
worker has ~6x the median TTFT, ~2.8x the TPOT and ~0.3x the throughput of one
upstream server. Even our sequential path (no contention) has ~3.7x the TTFT of a
loaded upstream server. Prefix-aware routing improves our median TTFT ~33% over
round-robin but stays ~2.8x upstream-one. Three upstream servers are slower than one:
the processes share one GPU.

## Overlap sweep (8 concurrent, warm; TTFT p50 ms)

| Prefix overlap | Round-robin | Least-loaded | Prefix-only | Prefix-load |
|---|---|---|---|---|
| 0 | 175 ⚠ | 163 ⚠ | 169 ⚠ (1 run) | 161 ⚠ (1 run) |
| 0.25 | 143 ⚠ | 128 ⚠ (1 run) | 127 ⚠ | 128 ⚠ |
| 0.5 | 128 ⚠ | 98 ⚠ | 85 ⚠ | 86 ⚠ |
| 0.75 | 63 ⚠ | 59 ⚠ | 47 | 48 |
| 0.9 | 45 | 40 ⚠ | 30 ⚠ | 29 ⚠ |

Prefix caching works and dominates: TTFT falls ~5x from 0 to 0.9 overlap for every
policy. Prefix-aware policies help most at mid overlap (0.5: ~33% under round-robin)
and give no measurable gain at 0–0.25 overlap. Prefix-only and prefix-load are
indistinguishable here. This also explains why primary warm and cold cells match:
with 50% overlap, a 200-request run warms its own cache within the first requests.

## Load sweep (prefix-load, 3 workers, vs upstream 3 servers; warm, 50% overlap)

| Load | Ours TTFT p50 | Upstream TTFT p50 | Ours tok/s | Upstream tok/s |
|---|---|---|---|---|
| Closed, concurrency 1 | 54.5 ⚠ | 16.3 ⚠ | 127 | 346 |
| Closed, 4 | 63.6 | 30.0 ⚠ | 469 | 631 |
| Closed, 8 | 84.9 | 39.0 ⚠ | 641 | 951 |
| Closed, 16 | 115 ⚠ | 53.5 ⚠ | 875 | 1,224 |
| Closed, 32 | 362 ⚠, **51% rejected (429)** | 250, 0% rejected | 1,054 | 1,206 |
| Poisson 1 req/s | 53.4 ⚠ | 52.9 ⚠ | — | — |
| Poisson 4 req/s | 58.5 | 50.8 ⚠ | — | — |
| Poisson 8 req/s | 62.8 ⚠ | 33.9 | — | — |
| Poisson 16 req/s | 73.0 | 31.2 | — | — |

Upstream leads at every closed-loop level. At concurrency 32 our gateway's per-tenant
admission limit (8 per tenant, 4 tenants) rejected 308 of 600 requests in valid runs;
upstream has no admission control, so this cell is **not like-for-like** (rejections
stay in denominators; TTFT is over successes).

> **Affected by gateway limits (marked 2026-12-22).** The 5 closed-loop concurrency-32
> prefix-load runs (`load/r{0..4}-c4-prefix-load-warm`) are the only Phase 2 runs that
> had more than 24 requests in flight through our gateway (peak 32, reconstructed from
> client send and finish times). Besides the per-tenant limit, the gateway's then
> hard-coded limit of 24 concurrently active requests held at most 24 streaming. Treat
> this cell as a measurement of the old admission limits, not of serving capacity.
> Fixed on branch `fix/gateway-limits-pacing`, merged into main 2026-12-22 (`2c869cb`)
> (`-max-active`, default workers × slots; `-tenant-limit`; `-max-queue`); this cell was not
> re-measured. At 1 req/s open loop the two tie;
upstream's TTFT there is ~3x its closed-loop concurrency-1 value, plausibly GPU
power-state ramp-down between sparse requests. Not investigated; labeled observation.

## Workload variants (indicative only, 1–3 runs; prefix-load vs round-robin TTFT p50 ms)

Short prompts 17 vs 30; multi-turn 74 vs 107; prefix shift 63 vs 98; Zipf popularity
80 vs 101; long prompts 335 (prefix-load only); mixed lengths 88 (round-robin only).
Bursty cells lost 8–12% of requests to **client generator overload** (load-generator
cap, not server failures). Prefix-load is ahead in every pair measured, consistent
with the overlap sweep, but repetitions are too few for intervals.

## Fairness review

Matched: model file, tokenizer/template (verified), greedy parameters, context and
slots, batch sizes, threads, GPU layers, arrival traces, worker counts, timeouts,
SSE parsing, client. Dispatcher overhead measured and negligible.

Not matched, and direction of bias:

- **Prefill chunk 32** (ours) vs one 128-token batch (upstream): disadvantages ours on
  TTFT; required by the numerical contract. Likely a major part of the TTFT gap.
- **Gateway hop** (tokenization + HTTP to worker + SSE re-framing) exists only on our
  side; the upstream dispatcher is a raw pass-through. Disadvantages ours.
- **Admission control**: ours rejects above 8 in-flight per tenant; upstream queues.
  Affects concurrency 32 only.
- **Cache policy**: our saved-prefix slots and eviction vs upstream slot reuse.
  Overlap results show both reuse prefixes; relative effectiveness not isolated.
- **One shared GPU** for all processes: limits any multi-process configuration on
  this machine; three-process results are not multi-host evidence.
- Schedule-sensitive outputs: greedy outputs may differ across batching histories
  (known from P0.2); output hashes are recorded per request. Not analyzed per cell;
  output lengths are bounded and equal by construction (32 tokens), so throughput
  comparisons are not explained by length differences.

## Conclusions

1. On this machine our serving stack is substantially slower than matched upstream
   `llama-server` at every load level measured. This is an honest negative result.
2. The gap is mostly inside the single-worker path (chunked prefill, gateway hop,
   per-step scheduling), not routing: P1.5 diagnosis is the highest-value next step.
3. Prefix caching and prefix-aware routing work and matter at moderate-to-high
   prefix overlap; they do not close the gap to upstream.
4. P2 routing can add value only at the margin (offline estimator results in
   `IMPLEMENTATION_STATUS.md`); live P2 evaluation should follow P1.5.

Raw data: `artifacts/phase2-p1/runs/`, summary `artifacts/phase2-p1/summary.{md,json}`,
logs `artifacts/phase2-p1/*-console.log`, `overnight.log`.
