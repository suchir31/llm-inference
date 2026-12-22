# Routing workload redesign for the GPU scaling test (plan only, 2026-12-22)

Status: **plan; nothing rented.** Update 2026-12-22: R = 8 was **not accepted, cause not
established** (`docs/RETAINED_PROMPTS.md`); every case runs at **R = 4**. See "R = 4 plan" at the end.
Original status: plan; nothing implemented, nothing rented. Both cases below are fixed before
any GPU run, and both are reported whatever the results.

## Retained prompts per worker: 4 → 8

Today `LlamaBackend` keeps at most **4 retained prompts** per worker (LRU over whole
prompts; `n_seq_max = slots + 4`, `n_ctx = (slots + 4) × context`). llama-server with
`-np 8` keeps the last prompt of each of its 8 slots.

Change (not applied): `n_seq_max = slots + R` and `n_ctx = (slots + R) × context`, with R
configurable and default 4 (unchanged). R = 8 would match llama-server's 8 slot prompts.
`LLAMA_MAX_SEQ` is 256, so 16 sequences are allowed.

KV memory per worker (f16 KV; the n_ctx bound reserves a full context per retained prompt):

| Model | KV per token | R = 4 (24,576 cells) | R = 8 (32,768 cells) | Added |
|---|---|---|---|---|
| SmolLM2-135M (local) | 22.5 KiB (measured: 540 MiB) | 540 MiB | 720 MiB | **+180 MiB** |
| SmolLM2-1.7B (GPU plan; 24 layers, 32 KV heads × 64) | 192 KiB | 4.5 GiB | 6.0 GiB | **+1.5 GiB** |

Retained prompts share cells with the sequence they were copied from (`seq_cp` copies no
data), so actual use is only the cells the prompts occupy. Case B: 8 × ~1,100 = ~8,800
cells. With 8 active sequences at full context (16,384 cells), that needs the larger n_ctx.
A 1.7B worker with R = 8 needs about 7 GiB of GPU memory with weights (~1 GiB), so the
"at least 12 GB per GPU" requirement still holds.

Needs approval: it changes cache capacity, so the held-out numerical check and the
default 32/128 regression must be re-run.

## The two cases

Both use SmolLM2 chat prompts, Zipf popularity s = 1.2 across groups, 16 tenants, 32
output tokens, closed loop at 4 and 8 requests per worker, 1/2/4 workers, and the same
policies as the scaling plan.

| | Case A: fits in one worker | Case B: fits across 4 workers, not in one |
|---|---|---|
| Groups | 8 | 24 |
| Shared prefix | 141 tokens (current planned workload) | ~1,000 tokens (~780 words) |
| Prompt | 244 tokens | ~1,100 tokens |
| Prefix tokens in total | 1,128 | ~24,000 |
| One worker (R = 8) | all 8 prefixes fit (entries and tokens) | 8 of 24 entries; ~24k tokens ≈ a whole worker's KV |
| Four workers (R = 8) | — | 32 entries ≥ 24 groups; ~6k tokens per worker |
| Expected routing effect | small | large |

Generator change needed (not applied): `p1_workloads.make_trace` takes the number of
groups and shared-prefix length as parameters (today: 8 or 4 groups and `overlap × length`).

## Simulated prefix-hit rates

`bench/routing_sim.py`. Closed loop with equal service times; Zipf s = 1.2. Ours shows
R = 4 / R = 8. llama-server: 8 slot prompts per server, reusable only by an idle slot.
Upstream has no prefix-aware dispatch.

**Case A (8 groups):**

| Workers | Req/worker | Ours RR | Ours least-loaded | Ours prefix-only | Ours prefix-load | llama-server RR / LL |
|---|---|---|---|---|---|---|
| 1 | 4 | 72% / 100% | 72% / 100% | 72% / 100% | 72% / 100% | 65% |
| 1 | 8 | 72% / 100% | 72% / 100% | 72% / 100% | 72% / 100% | 25% |
| 2 | 8 | 72% / 100% | 72% / 100% | 100% / 100% | 88% / 100% | 25% |
| 4 | 4 | 72% / 100% | 72% / 100% | 100% / 100% | 94% / 100% | 66% |
| 4 | 8 | 72% / 100% | 72% / 100% | 100% / 100% | 93% / 100% | 25% |

**Case B (24 groups, ~1,000-token prefixes):**

| Workers | Req/worker | Ours RR | Ours least-loaded | Ours prefix-only | Ours prefix-load | llama-server RR / LL |
|---|---|---|---|---|---|---|
| 1 | 4 | 48% / 70% | 48% / 70% | 48% / 70% | 48% / 70% | 45% |
| 1 | 8 | 48% / 70% | 48% / 70% | 48% / 70% | 48% / 70% | 16% |
| 2 | 8 | 48% / 69% | 48% / 69% | 70% / 89% | 62% / 82% | 16% |
| 4 | 4 | 48% / 69% | 48% / 69% | 89% / 100% | 72% / 90% | 45% |
| 4 | 8 | 48% / 69% | 48% / 69% | 89% / 100% | 70% / 89% | 16% |

Uniform popularity (sensitivity, 24 groups): 4 workers, R = 8: RR/LL 34%, prefix-only
100%, prefix-load 74–76%, llama-server 4–20%.

## What this means for the comparison

- **Case A with R = 8:** every policy reaches ~100% hits, so routing differences come
  from load balance only. This is the control case: routing should help little.
- **Case B:** prefix-aware routing should matter (4 workers, R = 8: 100% vs 69% for
  RR/LL). A miss costs ~1,000 tokens of prefill, so the TTFT effect should be large.
- **llama-server is not cache-matched under load.** A slot reuses its prompt only when
  idle; at 8 requests per server, usually just the freed slot is idle, so hits fall to
  16–25%. Our retained prompts are separate from active sequences. Any TTFT advantage
  of ours over upstream in these cases may come from this cache design, not routing.
  Report hit rates (`cache_hit_token_ratio`) beside every latency.
- **Correction:** an earlier estimate (2026-12-22) gave llama-server ~99–100% hits. That
  model ignored slot occupancy. The figures above replace it.
- Simplifications: equal service times, no queueing-time model, prefix-load spill
  modelled as "≥ 2 more in flight than the least loaded". Real hit rates will differ;
  the run measures them.

## Before any GPU run (needs approval)

1. R configurable, set to 8 for both cases. Re-run the held-out check and default regression.
2. Generator parameters for groups and prefix length; Case A and Case B traces fixed and hashed.
3. `bench/scale_cuda.py`: run both cases; report hit rate with every row. Roughly doubles
   run count (120 runs, ~5.7 h, ~23 GPU-hours on one 4-GPU host).

## R = 4 plan (2026-12-22)

R = 8 failed its numerical check, so both cases run with **4 retained prompts per worker**.
Case B is unchanged (24 groups, ~1,000-token prefixes). **4 workers x 4 retained = 16
prompts < 24 groups: not every group fits, even with perfect routing.**

### Gate (fixed before the R = 4 simulation)

Simulate R = 4 hit rates for round-robin, least-loaded, prefix-only, prefix-load and
llama-server. **If prefix-load is not at least 10 points above round-robin in every
multi-worker Case B cell (2 and 4 workers x 4 and 8 per worker), stop and report** before
the KV check, metrics, matrix or dry run.

Prefix-load is modelled with the router's real cost, `uncached/prefill_rate + min(1000,
load x load_penalty)` with the gateway defaults (2 tokens/ms, 5 ms), which
`scale_cuda.py` uses; the earlier "2 more in flight" spill rule is retired. Sensitivity:
20 tokens/ms.

### GPU correctness rule (fixed 2026-12-22, before any GPU run)

- **Hard gate on CUDA:** adapter vs direct llama.cpp, same schedule, same R (4):
  **0 integration failures** (`bench/scale_cuda.py validate`; no comparisons = fail).
- **Reported, not gated on CUDA:** per-scenario margin change, next-token flips,
  trajectory changes, strict failures. The 0.018982 margin limit was measured on Metal with
  the 135M model and does not transfer to CUDA / 1.7B.
- This changes no Metal limit and no past result.

### Results (2026-12-22; simulation, analysis and a Mac dry run; nothing rented)

**Tenant mapping (found before the simulation).** The gateway's cache namespace is
`fingerprint/tenant`. The trace planned earlier set tenant = request id mod 16, independent
of group, so a group's prefix could be reused only by requests of the same tenant: 24 groups x
16 tenants = up to 384 distinct prefixes for us, while llama-server shares across tenants.
Both cases now use **tenant = group** (`make_trace(..., tenant_mode='group')`, tenant
`bench-g<group>`). The gateway's per-tenant limit is set to the run's concurrency
(`-tenant-limit`), because a hot group may hold every slot. **Confirmed by the user 2026-12-22.**

**Step 5a: R = 4 hit-rate simulation** (`python3 bench/routing_sim.py r4`; closed loop,
Zipf 1.2, 20,000 requests, first 10% excluded; prefix-load with the router's real cost):

| Workers | Req/worker | RR | Least-loaded | Prefix-only | Prefix-load | PL - RR | llama-server, cache-ram 0 (RR / LL) |
|---|---|---|---|---|---|---|---|
| 1 | 4 | 48% | 48% | 48% | 48% | +0 | 45% / 45% |
| 1 | 8 | 48% | 48% | 48% | 48% | +0 | 16% / 16% |
| 2 | 4 | 48% | 48% | 70% | 70% | **+22** | 45% / 45% |
| 2 | 8 | 48% | 48% | 70% | 70% | **+22** | 16% / 16% |
| 4 | 4 | 48% | 48% | 89% | 89% | **+41** | 45% / 45% |
| 4 | 8 | 48% | 48% | 89% | 89% | **+41** | 16% / 16% |

Gate: **PASS with tenant = group** (minimum +21.5 points; seeds 12 and 13: +21.7/+21.8 at 2
workers, +40.5/+41.8 at 4 workers). With the earlier tenant = id mod 16 mapping every policy of
ours gets 0-16% and the gate would FAIL (+0); that mapping is not used.
4 workers x 4 retained = **16 prompts < 24 groups**: even prefix-only stays at 89%.
Prefix-load equals prefix-only here: with the default 2 tokens/ms a ~1,000-token hit is worth
~500 ms, against 5 ms per request in flight, so it leaves the holder only when loads differ by
~100 (20 tokens/ms: 86-88%).
Case A at 4 workers (8 groups, R = 4): RR 72%, prefix-load 100%, llama-server cache-ram 0: 66% (c=4) / 25% (c=8).

**Step 5b: KV memory fit, 8 active + 4 retained (R = 4).**
`n_ctx = (8 + 4) x 2048 = 24,576` cells per worker (unified KV). Worst case, no shared cells:
8 active x (1,171 max prompt + 32 output) + 4 retained x 1,171 = 9,624 + 4,684 = **14,308
cells (58%)**; with the measured mean prompt (1,107) 13,540. Retained and active sequences
that share a prefix share cells (`seq_cp`), so actual use is lower. The pinned llama.cpp
searches for free cells without requiring them to be contiguous (`find_slot(ubatch, cont=false)`),
so holes from released sequences are usable; no defrag is needed. The adapter's only
eviction is the R-count LRU; running out of cells would surface as `llama_decode` failure and
quarantine, not as a silent eviction. Mac dry run (1 worker, 8 per worker, Case B, 40
requests): 0 failures, no decode failure or quarantine in the worker log. At 1.7B (192 KiB per
cell) the 24,576-cell context reserves 4.5 GiB; the worst case uses 2.6 GiB.

**Step 6: metrics (fixed).** Primary: TTFT mean and TTFT p95. Secondary: TTFT p50, output
tok/s, prefix-hit rate (reused prompt tokens / prompt tokens). Also reported: TPOT p50/p95,
E2E p50/p95, failures, and change vs ours round-robin at the same workers and load
(positive = loss). `bench/run.py` now records `ttft_mean_ms`, `ttft_p95_ms`, and for
llama-server the hit rate from `usage.prompt_tokens_details.cached_tokens` (before, its hit
rate was not measured). Summary tables list every cell, losses included.

**Step 7: llama-server prompt cache (pinned `e1c548b`).** The pinned server has a RAM prompt
cache: `--cache-ram` **default 8192 MiB** (`common/common.h`: `cache_ram_mib = 8192`; 0
disables; disabled by default only for "decision" models, not this one), with
`cache_idle_slots = true` (idle slots are saved to it when a new task starts) and
`--slot-prompt-similarity 0.1`. On launch it saves the slot's outgoing prompt and restores the
saved prompt with the longest common prefix (kept fraction >= 0.25). `--cache-reuse` (KV
shifting, default 0) does not apply to shared prefixes.
**Every llama-server run so far used `--cache-ram 0`** (P1 on this Mac, `upstream_pool.py`,
`compare_server.py`, and the GPU plan): idle-slot reuse only. That understated llama-server
whenever prompts recur under load. The GPU plan now uses **`--cache-ram 8192` (its default,
stated explicitly; confirmed by the user 2026-12-22)**: the best reasonable setting, as each server can hold
8192 / (1,132 x 192 KiB = 212 MiB) = **38 Case B prompts > 24 groups**. Simulated hit rate
with it: **~100% in every Case B and Case A cell** (ours: 48-89%). A restore copies the saved
state (~212 MiB at 1.7B) into the slot; the run measures what that costs in TTFT.
Preflight requires >= 64 GB system RAM (see Machine spec). Expect llama-server to lead on hit rate in
Case B; report it as is.

**Step 8: matrix and estimate** (`python3 bench/scale_cuda.py estimate`):

| Case | Workers | Req/worker | Systems | Runs (3 reps) |
|---|---|---|---|---|
| B | 1 | 4, 8 | ours (one policy) + llama-server | 12 |
| B | 2, 4 | 4, 8 | ours RR, LL, prefix-only, prefix-load + llama-server | 60 |
| A | 4 | 4, 8 | ours RR, prefix-load | 12 |

84 runs x 300 requests, repetition-major (every cell of rep 0, then rep 1, then rep 2).
Estimate: runs 2.13 h + setup 0.75 h = 2.9 h wall = 11.5 GPU-hours (superseded below: 12.1 with calibration).
Assumed: 50 s overhead per run; requests/s per worker Case B 2.5 (4/worker) and 4.0
(8/worker), Case A 6 and 10. At half those rates: ~15.5 GPU-hours. **Guard:** `estimate` refuses
above `--budget-gpu-hours` (16), and `run` stops before any run that would pass 16 GPU-hours
since preflight, leaving whole repetitions.

**Step 9: Mac dry run** (`python3 bench/scale_cuda.py all --dry-run`; Metal, 135M, 1 worker
per case, 40 requests, on battery; **functional check only, not performance**): validate 0 /
3,915 integration failures (R = 4); 4/4 runs ok, 160/160 requests; Case B prompts 1,092-1,171
tokens (mean 1,107), same-group reuse 995 tokens; llama-server hit rate now measured; tenant
limits applied (Case B 8, Case A 4). Artifacts: `artifacts/scale-cuda-dryrun/`.

## Decisions confirmed (2026-12-22)

1. **One tenant per group** in both cases (`tenant_mode='group'`; gateway `-tenant-limit` = run concurrency).
2. **llama-server with its default 8,192 MiB RAM prompt cache** (`--cache-ram 8192`, stated explicitly).
   Earlier llama-server results used `--cache-ram 0` and are labelled so.

## Hotspot check (simulation only, `python3 bench/hotspot_sim.py`)

Step-level model of our workers (8 slots, chunk 32, budget 128, R = 4, 32 output tokens) behind
the gateway's real policies, closed loop, Case B (prompt 1,107, prefix 996 tokens, Zipf 1.2, 24
groups, tenant = group), 6,000 requests, first 10% excluded. Gateway status and hints refresh
every 1 s (the real poll interval); its in-flight count is live. **Assumed** GPU step time
12 ms + 0.08 ms/token (not measured). TTFT includes queueing at the worker. "Peak queued" =
requests waiting while all 8 slots are busy. Last row of each group: prefix-load with the
values the calibration rule would set on this simulated worker (2.21 tokens/ms, 33.1 ms/request).

| workers | req/worker | policy | busiest worker share (fair) | peak active / 8 | peak queued (all slots busy) | hit rate | TTFT mean | TTFT p95 |
|---|---|---|---|---|---|---|---|---|
| 2 | 4 | round-robin | 50% (50%) | 7 | 0 | 46% | 376 | 704 |
| 2 | 4 | least-loaded | 50% (50%) | 4 | 0 | 47% | 374 | 700 |
| 2 | 4 | prefix-only | 51% (50%) | 8 | 0 | 61% | 306 | 731 |
| 2 | 4 | prefix-load (2.00 tok/ms, 5.0 ms) | 50% (50%) | 8 | 0 | 60% | 310 | 730 |
| 2 | 4 | prefix-load (2.21 tok/ms, 33.1 ms) | 54% (50%) | 8 | 0 | 60% | 308 | 724 |
| 2 | 8 | round-robin | 50% (50%) | 8 | 5 | 48% | 556 | 1208 |
| 2 | 8 | least-loaded | 50% (50%) | 8 | 0 | 48% | 489 | 948 |
| 2 | 8 | prefix-only | 55% (50%) | 8 | 8 | 58% | 474 | 1105 |
| 2 | 8 | prefix-load (2.00 tok/ms, 5.0 ms) | 52% (50%) | 8 | 8 | 55% | 571 | 1410 |
| 2 | 8 | prefix-load (2.21 tok/ms, 33.1 ms) | 51% (50%) | 8 | 8 | 51% | 582 | 1364 |
| 4 | 4 | round-robin | 25% (25%) | 7 | 0 | 47% | 372 | 702 |
| 4 | 4 | least-loaded | 25% (25%) | 4 | 0 | 46% | 379 | 702 |
| 4 | 4 | prefix-only | 40% (25%) | 8 | 6 | 80% | 193 | 674 |
| 4 | 4 | prefix-load (2.00 tok/ms, 5.0 ms) | 38% (25%) | 8 | 5 | 81% | 188 | 674 |
| 4 | 4 | prefix-load (2.21 tok/ms, 33.1 ms) | 26% (25%) | 8 | 2 | 76% | 216 | 690 |
| 4 | 8 | round-robin | 25% (25%) | 8 | 6 | 47% | 580 | 1253 |
| 4 | 8 | least-loaded | 26% (25%) | 8 | 0 | 47% | 494 | 972 |
| 4 | 8 | prefix-only | 39% (25%) | 8 | 21 | 77% | 455 | 1116 |
| 4 | 8 | prefix-load (2.00 tok/ms, 5.0 ms) | 28% (25%) | 8 | 12 | 70% | 496 | 1377 |
| 4 | 8 | prefix-load (2.21 tok/ms, 33.1 ms) | 27% (25%) | 8 | 15 | 60% | 563 | 1497 |

Faster-GPU sensitivity (6 ms + 0.05 ms/token; calibrated 4.22 tokens/ms, 17.4 ms) shows the same
pattern; full output in `artifacts/hotspot_sim.md` (regenerate with the command above).

What it shows (model, not measurement):
- **Hotspots are real with prefix-aware routing.** At 4 workers the busiest worker gets 39-40% of
  requests under prefix-only (fair share 25%); at 8 per worker it peaks at 21 queued behind 8 busy
  slots. Round-robin and least-loaded stay at 25-26%.
- **4 x 4:** prefix-only / prefix-load (defaults) cut mean TTFT about in half vs RR/LL (188-193 vs
  372-379 ms); p95 is similar (674 vs ~700 ms).
- **4 x 8:** prefix-only has the best mean (455 ms) but least-loaded has the best p95 (972 vs 1,116 ms),
  because the hot worker queues. Prefix-load (defaults) sits between on hits but has the worst p95 of
  the prefix policies; calibrated prefix-load spreads load (27%) but loses hits (60%) and is worse
  than prefix-only on mean and p95.
- **2 workers:** small differences; at 2 x 8 least-loaded has the best p95.
- **Does prefix-load differ from prefix-only once calibrated?** Yes at 4 workers: calibrated
  prefix-load gives up hits for balance (4 x 4: 76% vs 80% hits, 216 vs 193 ms mean; 4 x 8: 60% vs
  77%, 563 vs 455 ms). With the defaults it is close to prefix-only at 4 per worker. Hit rates are
  below the idealised hit-rate simulation (89%) because hints are up to 1 s stale.
- Simplifications: assumed linear step time; no tokenization or network time; the hint cap (256
  per worker, newest of 4 retained prompts advertised to 832 tokens) is not modelled.

## Routing calibration rule (fixed 2026-12-22, before any GPU result)

- Flags already exist and keep their defaults: gateway `-prefill-rate` (tokens/ms; prefill cost per
  token = 1 / rate; default 2) and `-load-penalty` (ms per request in flight; default 5). No new flags.
- **Rule:** on the GPU host, `scale_cuda.py calibrate` measures both on **one** worker, **once**,
  after validation and before the matrix: (a) prefill cost per token = least-squares slope of TTFT vs
  uncached prompt tokens at concurrency 1 on a Case B trace (160 requests); (b) queue cost per
  request = slope of mean TTFT vs requests in flight on a one-group trace (all hits) at 1, 2, 4, 8,
  12, 16 in flight (the gateway admits 16 so requests beyond 8 queue at the worker). The values are
  written to `calibration.json`, which `calibrate` refuses to overwrite; `run` refuses without it
  and passes the same `-prefill-rate` / `-load-penalty` to every run of the matrix. **No tuning after
  any routing result.** A non-positive prefill cost or negative queue cost stops the test.
- These values change only prefix-load's choices; other policies ignore them.
- Mac dry run exercised the stage (values not used for anything): 0.209 ms/token, 9.2 ms/request.

## Trim and estimate

With 1 worker, routing policy does not matter: Case B at 1 worker runs **one policy (least-loaded)
plus llama-server** (12 of 84 runs); Case A runs only at 4 workers. Estimate
(`scale_cuda.py estimate`): 84 runs, run time 2.13 h + setup 0.9 h (now including calibration) =
**3.0 h wall = 12.1 GPU-hours** on one 4-GPU host; guard at 16.

## Machine spec

One host with >= 4 NVIDIA GPUs (>= 12 GB each) and **>= 64 GB system RAM**: each llama-server may hold
up to 8 GiB of prompt cache (32 GiB for four), plus workers, client and OS. Preflight checks
physical memory >= 64e9 bytes (64 GB) and stops otherwise.

## Pilot and machine (2026-12-22)

`python3 bench/scale_cuda.py pilot`: preflight, build, validate, calibrate (the one-time routing
calibration), 1 vs 2 workers at 8 requests each on the Case B trace (ours least-loaded +
llama-server), verdict. **PASS** (fixed before any pilot) = 0 integration failures and 0 failed
requests; ours 2-worker tok/s >= 1.7x 1-worker; client and gateway each < 70% of one core in every
run; within 60 minutes of preflight. Mac dry run: all stages ran; verdict not applicable
(both workers share one Mac GPU; scaling 1.16x).
Machine, setup and cost: [GPU_RUNBOOK.md](GPU_RUNBOOK.md) (AWS g6.12xlarge, pilot on 2 of its 4
GPUs, then the full run on the same host; <= ~13 GPU-hours in total).
