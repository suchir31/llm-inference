# P1.5 worker-efficiency diagnosis

Status: **measurement complete; nothing adopted.** Approved 2026-12-21 as
measurement only. Diagnostic variants ran in a separate build (`build-diag`, compiled
with `-DCLUSTER_DIAG`; production builds are unaffected because the instrumentation
is behind that macro). Chunk-128 runs are diagnostic: chunk size is a numerical
change under the serving contract and is not adopted.

## Method

`bench/p15_diag.py`: one worker, concurrency 1, unique prompts (random leading id,
so no cached prefix past the system prompt) at 8–512 words (56–560 prompt tokens),
10 requests per length, 32 output tokens. Host gate valid before and after.
Per-configuration TTFT linear fit (intercept + ms/token), TPOT median, and worker
loop timing from the diagnostic build. Raw rows: `artifacts/phase2-p15/`.

## Results

| Configuration | TTFT @176 tok | TTFT @560 tok | TPOT ms | Busy loop µs | Status rebuild µs |
|---|---:|---:|---:|---:|---:|
| Ours, current (gateway, chunk 32, 1 ms sleep) | 53.6 | 116.6 | 6.12 | 6,993 | 95 |
| Direct to worker (no gateway hop) | 45.5 | 156.1 | 6.93 | 7,483 | 105 |
| No loop sleep | 34.4 | 110.0 | **2.42** | 2,924 | 38 |
| Status rebuild every 100 ms | 70.4 | 162.8 | 6.98 | 7,438 | 17 |
| No sleep + status every 100 ms | 34.4 | 110.7 | 2.38 | 2,899 | 0 |
| Chunk 128 (diagnostic) | 43.9 | 75.2 | 8.56 | 9,591 | 178 |
| **Chunk 128 + no sleep + status 100 ms (diagnostic)** | **15.4** | **42.5** | **2.37** | 2,512 | 0 |
| Upstream llama-server | 14.8 | 42.2 | 2.38 | — | — |

## Attribution

1. **The worker loop's sleep is the dominant decode cost.** The engine thread calls
   `sleep_for(1 ms)` after every step, even with active sequences. Measured busy-loop
   time drops from ~7.0 ms to ~2.9 ms without it, so each "1 ms" sleep actually costs
   ~4 ms (macOS timer coalescing). Removing it brings TPOT from 6.1 ms to **2.4 ms,
   equal to upstream**, and removes ~20–30 ms of TTFT on short prompts.
2. **Chunk-32 prefill is the dominant long-prompt TTFT cost.** With the sleep removed,
   TTFT at 560 tokens is 110 ms at chunk 32 versus 42 ms at chunk 128 (equal to
   upstream). Changing chunk size is a numerical change: requires a new decision (P3).
3. **Gateway hop: not material.** With the sleep removed, gateway-path intercept is
   ~1 ms. The direct-path rows are noisier and not lower overall.
4. **Per-step status rebuild: negligible** (≤0.2 ms per loop; throttling it has no
   measurable effect).
5. **Prefix cache: working** (P1 overlap sweep), not a cause.

With both changes, the single worker matches upstream `llama-server` on TTFT and TPOT
at concurrency 1. The P1 gap is explained by these two worker-loop/configuration
choices, not by the model, the backend, or routing.

## Also found

- Worker status reports `queue_ms` as queued requests × 5 ms, a placeholder, not a
  measurement. P2's estimator uses it; it should be measured before live P2 runs.

## Proposed fixes (need approval; none applied)

| Fix | Expected effect | Numerical contract |
|---|---|---|
| A. Engine loop: no sleep while sequences are active or queued; block on a condition variable when idle | TPOT ~6.1 → ~2.4 ms; lower TTFT | Does not change kernels, chunking or cache operations. Batch composition under concurrency already depends on arrival timing (accepted in P0.2), but loop timing shifts which requests share a step, so held-out numerical checks should be re-run to confirm the envelope. |
| B. Prefill chunk 32 → 128 (or adaptive, P3) | Long-prompt TTFT ~2.6x lower | **Numerical change**: requires a fresh numerical decision with the P0.2 held-out protocol |
| C. Measure real `queue_ms` in the worker | Correct P2 input | No numerical effect |

Recommended order: A and C (with regression tests, then P0.2 held-out re-check and
a P1 primary re-run), then decide B together with P3.

## Fixes A and C applied (2026-12-21, user approved)

- A: `engine/src/transport/worker.cpp` engine loop no longer sleeps while work exists;
  idle waits use `Scheduler::wait_for_work` (condition variable, 50 ms cap). `--tick-ms`
  test delay kept. C: status `queue_ms` is now `Scheduler::pending_age_ms()` (age of the
  oldest unadmitted request). Kernels, chunking and cache operations unchanged.
- Regression: C++ unit, Go `-race`, 10 process-integration and 30 Python tests pass.
  Strict real CPU suite unchanged: 23 passed, 1 failed at 0.882731 (original M1 FAIL).
  Metal held-out `serving_validation`: `results.jsonl` **identical to P0.2**
  (3,915/3,915 exact adapter comparisons, same 38 strict failures, same 2 trajectory
  changes). Real HTTP/SSE smoke 6/6 on Metal and CPU. Evidence:
  `artifacts/phase2-p15/fix-validation/`.
- P1 primary re-run with the fixed worker: `artifacts/phase2-p1-fix/` (in progress).
- B (chunk size) not applied: requires a numerical decision.


## Serving re-run with the fix (2026-12-22)

P1 primary re-run (3 repetitions, 41/48 valid): one worker TTFT −35 to −54%, TPOT −56 to −61%, throughput ×2.1–2.3; three workers TPOT −7 to −15%, throughput +6 to +16%; upstream unchanged. Table: `artifacts/phase2-p1-fix/before-after.md`.
