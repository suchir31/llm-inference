# P3: fixed prefill chunk 128 (approved 2026-12-22)

Scope (user decision 2026-12-22): fixed chunk 128, no adaptive controller, defaults
unchanged until results are reviewed. M1 strict failure (CPU max_abs 0.882731) stays
recorded as unresolved.

## Acceptance rule (written 2026-12-22 before any chunk-128 numerical run)

Run `build-metal/serving_validation models/model.gguf tests/fixtures/p02-heldout.json 99 0 128`
on Metal. Accept chunk 128 only if all of the following hold:

1. **Integration:** `integration_failures == 0` (adapter vs direct reference, every logits row).
2. **`chunk32_vs_chunk128` is no worse than the already accepted P0.2 Metal
   `fixed_chunk16` (16 vs 32) result** (`artifacts/phase2-p02/heldout-metal/results.jsonl`):

   | Metric (equal input history only) | Accepted 16 vs 32 | Limit for 32 vs 128 |
   |---|---|---|
   | max_abs | 0.064598 | ≤ 0.064598 |
   | trajectory changes (of 7 fixtures) | 1 (conversation_a @52) | ≤ 1 |
   | next-token flips (of 405 steps) | 1 | ≤ 1 |
   | min top-5 overlap | 0.8 | ≥ 0.8 |
   | max \|reference margin − candidate margin\| | 0.018982 | ≤ 0.018982 |

3. **Default unchanged:** the default run (`... 99`, CHUNK 32) produces a `results.jsonl`
   byte-identical to P0.2.

Strict failures (max_abs ≥ 1e-3) are reported as failures, as in P0.2. They do not by
themselves decide acceptance, because the accepted 16-vs-32 comparison already failed
the strict threshold 7/7. Acceptance is relative to that accepted result, under the
conditional numerical contract, not to the strict M1 gate.

Analysis: `python3 bench/p3_numeric.py RESULTS.jsonl`.

## Results

**Retained prompts: 4** in every run here ([RETAINED_PROMPTS.md](RETAINED_PROMPTS.md)).

### 1. Scheduler (`engine/include/cluster/scheduler.hpp`)

New opt-in `Config::whole_chunks` (default `false`; worker `--whole-chunks on|off`,
default off; `scripts/cluster.py --whole-chunks`). When on: the constructor requires
`budget >= chunk + slots` (136 for chunk 128, 8 slots); a prefill is scheduled only if
`min(chunk, remaining prompt)` fits in the step's remaining budget, otherwise it waits.
Decode is still scheduled first, so decoders are never displaced. Legacy behaviour
(prefill takes whatever budget is left) is unchanged and remains the default.

Unit tests (`engine/tests/test_engine.cpp`, 28/28 pass):
- `whole_chunks_config_requires_chunk_plus_slots`: budget 135 rejected, 136 accepted.
- `whole_chunks_full_128_with_0_to_7_decoders`: a 301-token prompt is prefilled as
  128, 128, 45 with 0–7 decoders; every step ≤ budget; every decoder gets 1 token/step.
- `legacy_chunk128_budget128_shrinks_with_decoders`: documents the old behaviour
  (first chunk = 128 − d).
- `legacy_chunk32_unchanged`: 32, 32, 32 with 0–7 decoders.
- `whole_chunks_multiple_prefills_no_partial_no_starvation`: 3 decoders + 5
  simultaneous 301-token prompts; every piece equals min(128, remaining); every
  started prefill is served within 8 steps; all complete; no leaks.
- `randomized_scheduler_whole_chunks`: 1,000-step randomized submit/cancel; max batch
  ≤ 136; no leaked sequences; cache invariants hold.

### 2. Batch limits

| Where | n_batch | n_ubatch | Other |
|---|---|---|---|
| Production adapter (`llama_backend.cpp`) | = budget (136 for 128/136) | = budget | `llama_batch_init(inputs.size())`; n_ctx = (slots+4)×context = 24,576; n_seq_max 12 |
| Harness, CHUNK 32 (default) | 128 | 128 | unchanged from P0.2 |
| Harness, CHUNK 128 | 256 | 256 | adapter budget 256 (mixed_batch = 2×128) |

**Correction (2026-12-22):** the step-5 run used n_batch = n_ubatch = 256, not the
production 136, and had no decoders sharing prefill steps. **The production 128/136
settings were not directly verified by step 5.** Check 1 below ran them directly and
**failed** the acceptance rule, so 128/136 is not numerically accepted.

### 3–4. Harness and fixtures

`serving_validation MODEL FIXTURES GPU [F32_CONTROL] [CHUNK]` (default 32). CHUNK
replaces 32 in the baseline and every scenario (hit, miss, mixed batch, eviction
pressure, cancel loop, reuse, after eviction, shared conversation); fixed_chunk16 is
kept; `chunk32_vs_chunk128` added (reference chunk 32, candidate chunk 128). For CHUNK ≠ 32 the
cancel point is at least one full chunk (bounded by prompt length − 1); CHUNK 32 keeps
the P0.2 formula, because changing it would alter the default output for the two
short fixtures (42 and 46 tokens).

Default run: `results.jsonl` **byte-identical to P0.2** (`artifacts/phase2-p3/heldout-default/`).

Held-out prompt lengths: 46, 42, 363, 1,470, 324, 325, 257 tokens. Five exceed 128,
so no new fixture file was needed.

### 5. Numerical acceptance, harness settings (256/256, no decoders): pass (`artifacts/phase2-p3/heldout-chunk128/`). Superseded by Check 1.

| Metric | Accepted 16 vs 32 (P0.2) | 32 vs 128 | Result |
|---|---|---|---|
| Integration failures | — | 0 / 4,331 (max_abs 0) | pass |
| max_abs (equal history) | 0.064598 | 0.045274 | pass |
| Trajectory changes | 1 | 0 | pass |
| Next-token flips | 1 / 405 | 0 / 416 | pass |
| Min top-5 overlap | 0.8 | 0.8 | pass |
| Max margin change | 0.018982 | 0.012823 | pass |

Strict failures, reported as failures: chunk32_vs_chunk128 6/7; all scenarios at
chunk 128 44/58 (P0.2 at chunk 32: 38/51). Multi-token failures 1 (P0.2: 2).

### 6. Fingerprint

The worker fingerprint is the model checksum only (`dependencies.json`, passed by
`cluster.py`). Chunk, budget and whole_chunks are **not** included, so the gateway would
treat workers with mixed configurations as equivalent. Fix (recommended path, approved
2026-12-22): workers report `serving_config` (`c<chunk>-b<budget>-w<0|1>`) in
`/healthz`; the gateway's new `-serving-config` flag makes mismatched workers
ineligible (same handling as a fingerprint mismatch); `cluster.py` passes it. The
fingerprint stays the model identity and the prefix-cache namespace. Tests: Go
`TestServingConfigMismatchIneligible`; end to end, a fake worker `c32-b128-w0` is served
by a gateway requiring `c32-b128-w0` (HTTP 200) and refused by one requiring
`c128-b136-w1` (HTTP 503).

### 7. Benchmark (`bench/p3_bench.py`, `artifacts/phase2-p3/bench/`)

Metal, closed loop at concurrency 4, unique prompts (cold cache), least-loaded routing,
120 requests per run, 3 repetitions with rotated configuration order, 45 s cool-down,
P1 host gate. 34/36 runs valid; two cells have n = 2.

| prompt | workers | req/worker | chunk/budget | n | prompt tok | TTFT p50 | TTFT p95 | TPOT p50 | TPOT p95 | output tok/s |
|---|---|---|---|---|---|---|---|---|---|---|
| medium | 1 | 4.00 | 32-128-old | 3 | 331 | 95.0 | 102.8 | 3.31 | 3.57 | 641 |
| medium | 1 | 4.00 | 128-128-old | 3 | 331 | 41.0 | 62.9 | 4.90 | 5.18 | 665 |
| medium | 1 | 4.00 | 128-136-new | 3 | 331 | 41.7 | 88.8 | 5.73 | 5.85 | 584 |
| medium | 3 | 1.33 | 32-128-old | 2 | 331 | 114.9 | 142.6 | 5.64 | 8.22 | 423 |
| medium | 3 | 1.33 | 128-128-old | 3 | 331 | 44.5 | 71.6 | 5.19 | 6.81 | 578 |
| medium | 3 | 1.33 | 128-136-new | 3 | 331 | 50.5 | 77.0 | 5.36 | 6.99 | 552 |
| long | 1 | 4.00 | 32-128-old | 3 | 1507 | 614.8 | 714.7 | 7.32 | 11.37 | 150 |
| long | 1 | 4.00 | 128-128-old | 3 | 1507 | 346.8 | 489.9 | 20.47 | 22.23 | 135 |
| long | 1 | 4.00 | 128-136-new | 3 | 1507 | 419.6 | 544.6 | 24.55 | 26.11 | 114 |
| long | 3 | 1.33 | 32-128-old | 3 | 1507 | 686.5 | 881.0 | 8.04 | 18.34 | 129 |
| long | 3 | 1.33 | 128-128-old | 2 | 1507 | 276.0 | 462.3 | 8.68 | 15.67 | 211 |
| long | 3 | 1.33 | 128-136-new | 3 | 1507 | 276.6 | 461.3 | 8.93 | 17.24 | 201 |

Medians across valid repetitions of per-run percentiles. Cold cache, overlap 0, concurrency 4, least-loaded routing.

Relative to 32/128 (old):

| Case (concurrency 4) | 128/128 old (dropped) | 128/136 new |
|---|---|---|
| 3 workers (1.33 req/worker), medium: TTFT p50 / TPOT p50 / tok/s | −61% / −8% / +37% | −56% / −5% / +30% |
| 3 workers (1.33 req/worker), long | −60% / +8% / +64% | −60% / +11% / +56% |
| 1 worker (4 req/worker), medium | −57% / +48% / +4% | −56% / +73% / −9% |
| 1 worker (4 req/worker), long | −44% / **+180%** / −10% | −32% / **+235%** / −24% |

Findings:
- Chunk 128 cuts TTFT 2–2.5× in every case.
- **Three workers:** a clear win. TTFT falls ~60%, throughput rises 30–64%, and TPOT
  changes by −8% to +11%.
- **One worker under concurrent long prompts: TPOT regresses about 3×** (7.3 → 20–25 ms).
  Each 128-token prefill step makes the co-scheduled decode steps slower. This is the
  decode-interference trade-off the adaptive controller was meant to manage; it is out
  of scope (fixed chunk only).
- 128/136 (whole chunks) is not faster than 128/128 (legacy): about equal on three
  workers, slower on one worker. Hypothesis, not tested: n_ubatch 136 against 128
  (kernel alignment). Its value is correctness: every prefill has the validated chunk
  shape (128 or the prompt remainder) and decoders are never displaced; legacy 128/128
  produces 128 − d shapes that the held-out run did not exercise.

Default **not changed**. Concurrency 4 on 3 workers is only 1.33 requests per worker,
so the cluster result may not hold under load (Check 2, not run).

## Decision 2026-12-22

128/136 whole-chunk is the candidate default, **not approved**. 32/128 stays the default.
128/128 legacy is **dropped**. 2-hour soak not started.

## Check 1: exact production settings: **FAIL** (`artifacts/phase2-p3/check1-prod/`)

Command: `serving_validation models/model.gguf tests/fixtures/p02-heldout.json 99 0 128 136 1`:
chunk 128, n_batch = n_ubatch = adapter budget = 136, whole-chunk rule on (the
mixed_batch neighbour joins only if its whole chunk fits), and new scenarios with 3 and
7 decoders sharing every prefill and decode step (decoders first, as in
`Scheduler::tick`; batch ≤ 7 + 128 = 135). Same criteria as step 5. The default run was
re-checked first: byte-identical to P0.2 (`check1-default/`).

| Comparison (reference chunk 32) | max_abs | traj. changes | flips | min top-5 | max margin Δ | Result |
|---|---|---|---|---|---|---|
| Limit (accepted 16 vs 32) | ≤ 0.064598 | ≤ 1 | ≤ 1 | ≥ 0.8 | ≤ 0.018982 | |
| chunk 128, no decoders | 0.045274 | 0 | 0 | 0.8 | 0.017189 | pass |
| chunk 128 + 3 decoders | 0.052216 | 0 | 0 | 0.8 | **0.025566** | **fail** |
| chunk 128 + 7 decoders | 0.041615 | 1 (conversation_a @52) | 1 | 0.8 | **0.025894** | **fail** |

Integration (adapter vs direct, every logits row): 0 failures / 9,999, max_abs 0.
Strict failures, reported as failures: 76/86 comparisons; multi-token failures 3.

Both failures come from one step: `long_records` step 120, top-1 margin 3.708 (chunk 32)
against 3.682 (chunk 128 with decoders). The margin is large and the token is unchanged,
but the criterion was fixed before the run and is not relaxed.

Not measured (would separate cause from effect): the same decoder scenarios at chunk
32, i.e. whether decoders sharing a step alone exceed the margin limit under the current
default. P0.2 never measured decoders sharing prefill steps at any chunk size.

**Per the decision rule, P3 stops here.** Check 2 (load at concurrency 8 and 12) was not
run. The defaults, `cluster.py` and the docs' default statements are unchanged; no
adaptive controller was built.

