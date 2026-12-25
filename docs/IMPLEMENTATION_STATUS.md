# Implementation status

Last updated 2026-12-25. Current state first; history (newest first) below. Specification:
user brief plus the 11-page `Distributed_LLM_Serving_Architecture.pdf` (reviewed in the
first session; not available since) and [PHASE2_PLAN.md](../PHASE2_PLAN.md).

## Current status

| Area | Status | Evidence |
|---|---|---|
| **M1 strict numerical gate** | ❌ **FAIL**, 1e-3 limit unchanged. **Accepted as a known limit for this release (user decision, 2026-12-23).** The strict test runs with 0 GPU layers in every build, so its 0.882731 (1-token vs 32-token prefill) is a **CPU** result; with full Metal offload the same comparison gives **0.032097**. Proven causes (diagnostic builds; one fixture, model and machine): size-dependent kernel selection. CPU: the i8mm two-row Q4_K/Q6_K kernel alone reproduces a failure (0.824594); with BLAS, Accelerate, llamafile, repack, i8mm and SME off, 1 vs 32 is 0, and the remaining 1 vs 128 error (1.0876) is tiled flash attention at ≥ 64 tokens (0 when forced non-tiled). Metal: MMA (2–16 tokens), mul_mm on the tensor API (> 16) and the flash-attention vec/non-vec switch at 20 tokens; each alone exceeds 1e-3. Forcing the 1-token kernels everywhere gives 0 at every size tested but is 7.6× slower at 128-token prefill (12,267 → 1,616 tok/s) and still fails 36/51 held-out strict comparisons (baseline 38/51; remaining failures depend on cache history, suspected, not proven). Evidence: `diag/m1-kernel-paths` @ `6efe922` (CPU) and `diag/m1-metal-paths` @ `60af19d` (Metal, CPU tiled FA), not merged | [NUMERICAL_INVESTIGATION.md](NUMERICAL_INVESTIGATION.md), [P0 report](PHASE2_P0_REPORT.md) |
| P0 / P0.2 numerics | ✅ Done. Adapter = direct upstream logits, 3,915/3,915 per backend; conditional contract approved for limited Metal measurement | [P0.2 decision](PHASE2_P02_DECISION.md) |
| P1 Metal baselines | ✅ Done (reduced by user decision). Upstream `llama-server` faster at every load | [P1 report](PHASE2_P1_REPORT.md) |
| P1.5 diagnosis + fixes A/C | ✅ Done. Worker-loop sleep removed; one worker ~2× faster; re-run complete at 3 valid reps for all 48 primary cells | [P1.5](PHASE2_P15_DIAGNOSIS.md) |
| P2 `ttft-aware` routing | 🧪 **Experimental.** Code, tests and offline evaluation only; live runs skipped. **No live gain claimed** | [design](P2_P3_P4_DESIGN.md) |
| P3 prefill chunk | ⛔ Closed on **32/128** (default). Chunk 128 failed one numerical criterion with production settings; whole-chunk scheduling remains opt-in | [P3 report](PHASE2_P3_CHUNK128.md) |
| P4 membership + faults | ✅ Done. Reloadable membership; real-worker fault tests 6/6 | `artifacts/phase2-p4/real-faults.json` |
| P5 physical KV | ✅ Feasibility report only; no paging rewrite recommended | [P5 report](PHASE2_P5_KV_FEASIBILITY.md) |
| P6 multi-host + soak | 🟡 Multi-host documented, **not executed** (one machine); overnight 7 h soak on 32/128 on the merged build (`beb0327`) **PASS**: 2026-12-22 23:01:59 to 2026-12-23 06:02:29 local, 214 windows, 64,200 requests, 0 failures, 0 run errors; RSS growth workers −0.7 to −0.8%, gateway −4.7% (limit 10%); TTFT p50 drift +5.5% max (limit 25%); drained to 0 active/queued. Caveat: host memory pressure "warning" in 191 of 214 windows, swap peak 17.4 GB (mostly other apps on a 16 GB machine) (`artifacts/phase2-p6/soak-overnight-merged/check.json`); functional smoke soak passed. Network partitions and repeated failure sweeps not run | [MULTI_HOST.md](MULTI_HOST.md), `bench/p6_soak.py` |
| Gateway limits + fake pacing | ✅ Merged into main (2026-12-22, `2c869cb`). `-max-active` (default workers × slots), `-max-queue`, `-tenant-limit`; worker HTTP pool scales with slots; `--tick-ms` on a fixed clock. Free bottleneck test **PASS**: 4 workers 91.3% of ideal at 500 tok/s (was 59.4%), TTFT p95 46 ms (was 2,553 ms). Only P1 load-stage concurrency-32 runs were affected | `artifacts/bottleneck/`, [P1 report](PHASE2_P1_REPORT.md) |
| Retained prompts | `--retained` flag, **default 4**; R = 8 **not accepted, cause not established** (margin change 0.0228 > 0.018982 in 3 scenarios). **All Mac results: 4 retained** | [RETAINED_PROMPTS.md](RETAINED_PROMPTS.md) |
| Routing workload (GPU plan, R = 4) | 📝 Plan + Mac dry run; nothing rented. Gate passed (prefix-load +22/+41 pt over RR) with tenant = group (confirmed); llama-server at its default `--cache-ram 8192` (confirmed; earlier runs: 0); routing calibrated once on one worker before the matrix; hotspot simulation; 84 runs, est. 12.1 GPU-h (guard 16); host >= 64 GB RAM | [ROUTING_WORKLOAD_PLAN.md](ROUTING_WORKLOAD_PLAN.md) |
| CUDA build + correctness | ✅ **Done on one RTX 4090 (GPU 0) of a 2x RTX 4090 pod** (RunPod, 2026-12-23, bundle `096ea66`, SmolLM2-1.7B Q4_K_M, CUDA 13.2): `build ok`; validate (hard gate, rule fixed 2026-12-22): **0 of 2,961** adapter-vs-direct integration comparisons failed, max abs 0.0. Reported, not gated: 37 of 51 strict serving comparisons fail, as on Metal (M1 known limit). One run, one GPU model; not repeated | `artifacts/runpod-rtx4090-20261223/pilot-console.log`, `.../llm-inference/artifacts/scale-cuda-pilot/validate/summary.json` |
| CUDA correctness (A40) | ✅ **0 of 2,961** adapter-vs-direct failures, max abs 0.0, on one A40 (GPU 0) of a 2x A40 pod (RunPod, 2026-12-25, bundle `c75ba62`). Reported, not gated: 38 of 51 strict serving comparisons fail (M1 known limit) | [GPU_RESULTS.md](GPU_RESULTS.md), `artifacts/runpod-a40-20261225/` |
| GPU pilot, 2x A40 | ✅ **PASS** (2026-12-25): every check passed. Ours 2.02x (66.6 → 134.2 tok/s, median of 3), llama-server 1.83x; 12/12 runs ok, 7,603/7,603 requests; client CPU max 2.3% of a core per process, gateway max 12.7% (limit 70%); 26.8 min (limit 60). First attempt refused by a pre-run estimate bug, fixed in `c75ba62` (estimate only; no pass rule, limit or measurement changed). `/workspace` was not a separate volume (risk accepted by the user) | [GPU_RESULTS.md](GPU_RESULTS.md) |
| GPU pilot + host setup | ❌ **RTX 4090 pilot FAIL** (RunPod, 2x RTX 4090, 2026-12-23, ~29 min, ~$0.90): client CPU 76.9% of one core in the 2-worker ours run (rule < 70%, unchanged); validate 0/2,961 integration failures, 800/800 requests ok, ours scaling 1.88x (llama-server 2.25x), 11.1 min. Limits: 6.5–35 s runs, 1 rep, whole-process CPU window, 1 s `ps` resolution for the gateway, RTX 4090 not L4. New measurement settings written before any rerun (60 s load, 3 reps, multi-process client, per-process CPU from `/proc`), branch `measure/client-cpu`. **Stays FAIL:** not rerun on RTX 4090; the 2026-12-25 A40 pilot is a separate result on different hardware and is not combined with it | [GPU_PILOT_RTX4090_20261223.md](GPU_PILOT_RTX4090_20261223.md), [GPU_PILOT_RUNBOOK_RUNPOD.md](GPU_PILOT_RUNBOOK_RUNPOD.md), `artifacts/runpod-rtx4090-20261223/` |
| Merge (2026-12-22) | ✅ `fix/gateway-limits-pacing` merged into main before the overnight soak; gate 4w@500 tok/s 91.4/91.2/91.3% (median 91.3%); all suites pass except the known M1 | `artifacts/bottleneck-merge-gate/`, `artifacts/merge-tests/` |
| CUDA scaling test | 🟡 **1 and 2 GPUs measured on 2x A40** (2026-12-25, `scale_cuda.py all --mode 2gpu`): 42/42 runs ok, 1 failed request (HTTP 429, cause unknown) in 31,258. Scaling 1 → 2 GPUs: ours 2.02x (8 per GPU) and 1.98x (4 per GPU), llama-server 1.83x and 1.86x. **llama-server wins on latency:** lower TTFT mean in all four matched cells, higher tok/s in three. **Routing at 2 GPUs: little or no clear gain** (no clear gain at 8 per GPU; at 4 per GPU hit rate +5 to 6 points and TTFT mean −6 to −7% vs round-robin; TTFT p95 worse than least-loaded at both loads). **Not tested: 4 GPUs** (4-worker scaling, routing at 4 workers and hotspots, Case A) | [GPU_RESULTS.md](GPU_RESULTS.md), `artifacts/runpod-a40-20261225/` |
| P7 final report | 📝 **Draft** (2026-12-23), committed evidence only; not yet reviewed or approved | [P7_FINAL_REPORT.md](P7_FINAL_REPORT.md) |
| Release (M4) | ❌ Not release-ready | |

### GPU scope for this release

*2026-12-25:* the user replaced the 2026-12-23 decision for one 2x A40 session: pilot PASS and
the 2gpu matrix, 42/42 runs ([GPU_RESULTS.md](GPU_RESULTS.md)). 4 GPUs remain not tested. The
paragraph below is the 2026-12-23 state, kept for the record.

*2026-12-23:* No more GPU runs for this release. **Done on GPU:** CUDA build and the CUDA correctness gate on
one RTX 4090 (GPU 0) of a 2x RTX 4090 pod (0 of 2,961 adapter-vs-direct comparisons failed). **Recorded as FAIL and not rerun:**
the 2-GPU pilot (client CPU 76.9% of one core; limit 70%, unchanged). **Not tested on GPU:** the
fixed multi-process test client, the 2gpu matrix, 4-GPU scaling, and routing on GPUs. The
measurement fixes, `--mode 2gpu` and the runbooks stay in the repository for a later session.
Nothing in the report may describe GPU scaling or routing as measured beyond the pilot's 4
single runs and their limits.

### Progress check (2026-12-23, after the overnight soak)

P0/P0.2, the reduced P1 campaign and P1.5 fixes are complete. P2 remains
experimental without live validation; P3 chunk 128 was rejected; P4 fault tests
and P5 feasibility are complete. P6 is partial and P7 final reporting remains
outstanding (a README draft exists). These phases have different scopes, so a
single completion percentage would misrepresent acceptance.

The overnight soak passed its acceptance checks (`check.json` "pass": true):
2026-12-22 23:01:59 to 2026-12-23 06:02:29 local, 214 windows, 64,200 requests,
0 failures, 0 run errors, RSS growth below 0 for all processes, TTFT p50 drift
at most +5.5%, final drain to 0 active/queued. Caveat: host memory pressure was
"warning" in 191 of 214 windows and swap peaked at 17.4 GB, mostly from other
applications; this is reliability evidence, not a controlled performance result.
The CUDA full matrix and multi-host measurements remain unexecuted. One 2-GPU CUDA pilot ran
on RTX 4090 (2026-12-23) and is recorded as FAIL on client CPU. M1 still fails and release
is blocked.

*Update 2026-12-23 (later):* GPU work is closed for this release (see "GPU scope" above). P7
exists as a draft ([P7_FINAL_REPORT.md](P7_FINAL_REPORT.md)), pending review.

### Verification counts (2026-12-22)

| Suite | Result | Command |
|---|---|---|
| Deterministic C++ (`build/engine_tests`) | 28 passed, 0 failed | `./scripts/test.sh` |
| Real-model C++ (`build-real/engine_tests models/model.gguf`) | 29 passed, **1 failed** (M1, 0.882731, expected) | see REPRODUCIBILITY.md |
| Go gateway (`go test -race -count=1 -v`) | 39 top-level tests passed (api 18, routing 21) plus 2 subtests passed (41 results), 0 failed; rerun 2026-12-23 on `c8aae3c` (gateway code identical to main) | `artifacts/go-race-verify-2026-12-23.log` |
| Process integration | 10 passed, 0 failed | `./scripts/test.sh` |
| Python harness unit tests | 40 passed, 0 failed (merge verification) | `artifacts/merge-tests/python.log` |
| Held-out numerical, default 32/128 (Metal) | `results.jsonl` byte-identical to P0.2 (38 strict failures, 2 trajectory changes, 0 integration failures, as accepted) | `artifacts/phase2-p3/check1-default/` |
| ASan/UBSan, TSan (deterministic C++) | 28/28 and 28/28 | `build-asan/engine_tests`, `build-tsan/engine_tests` |
| P4 real-worker faults (Metal) | 6/6 pass | `bench/p4_real_faults.py` |

No numerical test is disabled; the strict real-model command is expected to exit nonzero.

## Milestone checklist (updated 2026-12-25)

### M0 — feasibility and foundation
- [x] Hardware and compiler inspection: Apple Silicon arm64, 16 GiB, 10 cores, macOS 25.5.0; Apple Clang 21.0.0; CMake 4.5.1; Python 3.9.6.
- [x] Repository-local Go 1.24.1 toolchain; no global installation.
- [x] llama.cpp API inspected and pinned to e1c548b6be9366e4186d13419877fcdf4cf3e9aa.
- [x] Apache-2.0 SmolLM2 135M Q4_K_M model downloaded, checksum recorded in dependencies.json.
- [x] Successful CPU model inference, sequence batch/chunk equivalence and prefix reuse test.
- [x] CMake, Go, Python test infrastructure and dependency fetcher.
- [x] Native Metal build and actual chat smoke verified; a 24-request smoke benchmark is recorded.
- [ ] External design review (cannot self-certify).

### M1 — single-node engine
- [x] Fake, reference decoder and llama backends; backend-independent scheduler interface.
- [x] Bounded queues, conservative full-context reservations, rotating prefill and decode scheduling.
- [x] Continuous batching, cancellation, deadlines, sequence cleanup, UTF-8-safe streaming.
- [x] Owned fixed-size physical blocks, immutable full-block sharing, private tails, refcounts, LRU and collision-safe namespace checks.
- [x] Causal paged/contiguous attention tolerance tests (float64, 1e-12), cached logits and full-prefix replay.
- [x] Real sequence-copy prefix cache; no physical paging claim for llama.cpp.
- [x] Real backend failure quarantines context rather than continuing uncertain state.
- [x] Deterministic C++ cases (28 as of 2026-12-22, including partial backend failure, 200 concurrent submissions/cancellations and the P3 whole-chunk scheduler tests). ASan/UBSan and TSan: see the verification table.
- [x] Stable short-fixture real-model equivalence test passes.
- [ ] **BLOCKER:** stricter real logits test fails for one-token versus 32-token prefill (max absolute difference 0.882731 in the original CPU configuration; 0.032097 with full Metal offload). Do not clear M1 numerical acceptance; see NUMERICAL_INVESTIGATION.md. Accepted as a known limit for this release (user decision, 2026-12-23); the box stays unticked and the test stays strict.
- [ ] Exhaustive real-model logits tolerance matrix, injected physical GPU faults and long-duration resource validation.
- [ ] Decoders sharing prefill steps were never validated at chunk 32 (found during P3 Check 1).

### M2 — distributed routing
- [x] Three worker processes; static membership, readiness after warmup, generation IDs and health expiry.
- [x] Go chat/models/health/metrics; bounded admission and per-tenant counts.
- [x] Shared tokenizer service; token hash parity across worker/router.
- [x] Round robin, least loaded, prefix-only and prefix-load; stale-summary fallback and capacity penalty.
- [x] Go load-vs-locality example test and namespace/generation/failure tests.
- [x] Bounded open/closed-loop workload generator; fixed seeds, manifests, raw request results, RSS sampling.
- [x] Initial fake and real-model routing sweeps, two alternating runs; regressions disclosed.
- [x] Online service-time estimator (P2 `ttft-aware`, **experimental**) with offline prediction-error report; no live routing gain claimed.
- [x] Matched P1 saturation/crossover sweeps (load and overlap; reduced run counts).
- [ ] Live evaluation of `ttft-aware` routing (skipped by user decision 2026-12-22).

### M3 — failures
- [x] One pre-output retry; explicit error/no DONE after output; no stream splicing.
- [x] Client cancellation, deadlines, overload, graceful drain and process restart.
- [x] Go tests pass under the race detector (36 as of 2026-12-22); 10 process integration cases pass.
- [x] Pluggable membership (static, reloadable file) and real-worker fault tests: 6/6 pass (P4).
- [x] Recorded crash/interruption/replacement timeline in bench/results/failure.
- [x] Health detection/restoration observed through per-worker metrics at 50 ms polling resolution.
- [ ] Extended soak/memory-growth campaign (script ready: `bench/p6_soak.py`; overnight 7 h soak on the merged build PASSED 2026-12-23: 64,200 requests, 0 failures; host memory pressure "warning" in 191 of 214 windows, swap peak 17.4 GB). Still open: network partitions and repeated failure sweeps.

### M4 — release
- [x] Build/launch/stop/smoke/benchmark/failure scripts.
- [x] CI configuration, Compose fake-backend deployment and Prometheus config.
- [x] Architecture/API/reproducibility/failure docs and ADRs.
- [x] Benchmark harness unit tests (30 pass as of 2026-12-22).
- [x] Initial matched single-server comparison and report, including negative TPOT and routing results.
- [x] Matched one- and three-server upstream `llama-server` pools (P1).
- [x] CUDA build and CUDA correctness gate on one RTX 4090 (GPU 0) of a 2x RTX 4090 pod: 0 of 2,961 adapter-vs-direct failures (2026-12-23, `artifacts/runpod-rtx4090-20261223/`).
- [x] 2-GPU performance evidence: 2x A40 pilot **PASS** and 2gpu matrix 42/42 runs (2026-12-25, [GPU_RESULTS.md](GPU_RESULTS.md)). The 2x RTX 4090 pilot (2026-12-23) stays **FAIL** (client CPU 76.9%, limit 70%).
- [ ] 4-GPU scaling and routing at 4 workers (including hotspots and Case A): not tested.
- [ ] Final release report (P7). Draft written 2026-12-23 ([P7_FINAL_REPORT.md](P7_FINAL_REPORT.md)); not reviewed or approved.
- [ ] Docker execution (Docker absent), independent clean-checkout reproduction and external reviewer sign-off.

## Known limits

Single host; no authenticated multitenancy, TLS, etcd, KV replication, request deduplication or transparent stream resume. Upstream `llama-server` is faster than this system on the measured Metal host. All three Metal workers share one GPU. Outputs can change with batching and cache history (M1). Fake/reference results do not measure LLM performance. Reference model is fixed-weight, one layer/one head/dimension 8. Real backend uses deprecated but pinned public batch APIs. Internal JSON protocol differs from a generated protocol stack. Synchronous backend calls can overshoot deadlines. Small-sample benchmark p99 is unstable; no universal speedup or release-complete claim.

## Disposition

M0 operational feasibility is demonstrated on CPU and Metal. M1 has substantial working functionality but its strict real-model numerical gate is not passed. M2/M3 have tested implementations and reduced evaluation campaigns. M4 is not release-ready. No PR or patch was submitted. Two paid GPU sessions were used. RunPod 2x RTX 4090 (2026-12-23, ~$0.90): 2-GPU pilot recorded as FAIL; CUDA build and correctness gate passed (0 of 2,961). RunPod 2x A40 (2026-12-25, $1.19/h): pilot PASS and the 2gpu matrix, 42/42 runs; correctness 0 of 2,961 ([GPU_RESULTS.md](GPU_RESULTS.md)). 4-GPU scaling and routing are not tested. All other runs were local. Raw evidence is archived under artifacts/.

## History (newest first)

### P3 fixed chunk 128 (2026-12-22): candidate not accepted; see [P3 report](PHASE2_P3_CHUNK128.md)

Opt-in whole-chunk scheduling (`--whole-chunks`, budget ≥ chunk + slots) with unit
tests; harness CHUNK/BATCH/WHOLE options (default run byte-identical to P0.2);
serving-config check (`/healthz serving_config`, gateway `-serving-config`). At
harness settings chunk 128 passed. With the **exact production settings** (128/136,
n_ubatch 136, active decoders) it **failed** one fixed criterion (max margin change
0.0256 against a limit of 0.0190; one step, token unchanged). Defaults stay 32/128;
128/128 dropped; Check 2 (load) and the soak were not run. P5 report:
[PHASE2_P5_KV_FEASIBILITY.md](PHASE2_P5_KV_FEASIBILITY.md). Multi-host:
[MULTI_HOST.md](MULTI_HOST.md) (not executed).

### Fixed-worker P1 primary re-run, P2 re-eval, P4 real faults (2026-12-22)

*Gap fill 2026-12-22 09:27–09:40 (user request):* the 7 skipped cells were re-run with
the same settings and host gate; **all 48 primary cells now have 3 valid runs**
(600 requests each, 0 failed). The table below predates the gap fill; current
medians are in `artifacts/phase2-p1-fix/summary.md` and the README.

Fixes A (event-driven engine loop instead of the unconditional 1 ms sleep) and C
(`queue_ms` = real age of the oldest pending request) were applied (approved
2026-12-21), and the P1 primary stage was re-run with the fixed worker, chunk 32
unchanged. **Deviation:** cut to 3 repetitions (user decision 2026-12-21, thermal
throttling on the fanless host) with a 45 s cool-down before each cell. Valid runs
41/48; 7 cells skipped for memory (host gate never re-passed, `sudo purge` needs a
password): r0 round-robin cold, r0 prefix-only warm, r0 prefix-load cold+warm,
r2 upstream-three warm, r2 round-robin cold, r2 prefix-only warm. Cells with fewer
than 3 valid runs are indicative only. Evidence: `artifacts/phase2-p1-fix/`.

Before (original P1) → after (fixed worker), medians across valid runs:

| target | cache | n (before/after) | TTFT p50 ms | TPOT ms | output tok/s |
|---|---|---|---|---|---|
| sequential | cold | 5/3 | 84.4 → 55.2 (-35%) | 6.40 → 2.48 (-61%) | 112 → 234 (+110%) |
| sequential | warm | 5/3 | 85.3 → 55.5 (-35%) | 6.44 → 2.48 (-61%) | 110 → 235 (+112%) |
| ours-one | cold | 4/3 | 139.1 → 64.3 (-54%) | 12.01 → 5.19 (-57%) | 232 → 524 (+126%) |
| ours-one | warm | 5/3 | 137.4 → 64.3 (-53%) | 11.78 → 5.14 (-56%) | 238 → 523 (+119%) |
| round-robin | cold | 5/1 | 96.7 → 96.9 (+0%) | 6.74 → 6.16 (-9%) | 388 → 413 (+6%) |
| round-robin | warm | 5/3 | 95.2 → 98.7 (+4%) | 6.72 → 6.03 (-10%) | 388 → 417 (+7%) |
| least-loaded | cold | 5/3 | 70.9 → 73.4 (+4%) | 6.10 → 5.49 (-10%) | 429 → 456 (+6%) |
| least-loaded | warm | 4/3 | 71.1 → 71.7 (+1%) | 6.15 → 5.23 (-15%) | 434 → 502 (+16%) |
| prefix-only | cold | 5/3 | 63.7 → 63.1 (-1%) | 5.96 → 5.37 (-10%) | 456 → 502 (+10%) |
| prefix-only | warm | 5/1 | 64.0 → 60.4 (-6%) | 5.90 → 5.46 (-7%) | 471 → 506 (+8%) |
| prefix-load | cold | 5/2 | 64.2 → 63.8 (-1%) | 6.04 → 5.57 (-8%) | 460 → 493 (+7%) |
| prefix-load | warm | 4/2 | 62.9 → 61.1 (-3%) | 5.93 → 5.37 (-9%) | 470 → 517 (+10%) |
| upstream-one | cold | 5/3 | 22.5 → 22.5 (+0%) | 4.22 → 4.20 (-0%) | 782 → 786 (+0%) |
| upstream-one | warm | 5/3 | 23.1 → 23.0 (-1%) | 4.22 → 4.22 (+0%) | 796 → 793 (-0%) |
| upstream-three | cold | 5/3 | 30.4 → 30.4 (+0%) | 4.88 → 4.93 (+1%) | 628 → 626 (-0%) |
| upstream-three | warm | 5/2 | 29.7 → 30.6 (+3%) | 4.87 → 4.92 (+1%) | 635 → 625 (-2%) |

- Upstream is unchanged (within ±3%), so host conditions are comparable.
- One worker: TTFT −35 to −54%, TPOT −56 to −61%, throughput more than doubles.
  Sequential TPOT 2.48 ms is now close to upstream's single-stream 2.38 ms (P1.5).
- Three workers: TPOT −7 to −15%, throughput +6 to +16%, TTFT unchanged. Under
  load the old loop seldom slept, so the fix helps less; the remaining gap against
  upstream (TTFT 60–99 vs 22–31 ms) is chunk-32 prefill and batching (P3 territory).
- **P2 offline re-eval** on fixed-worker data (`artifacts/phase2-p2/offline-eval-fixed-worker.json`):
  estimator MAE beats the naive running median in every cell (sequential 1.9 vs 6.1 ms,
  ours-one 6.3 vs 10.6, round-robin 8.8 vs 15.0, least-loaded 10.0 vs 17.5,
  prefix-only 7.1 vs 7.7, prefix-load 7.9 vs 8.7). Three-worker cells approximate.
  No live routing gain is claimed.
- **P4 real-worker fault tests** (`bench/p4_real_faults.py`, 3 Metal workers +
  gateway with `-workers-file`; `artifacts/phase2-p4/real-faults.json`): 6/6 PASS:
  kill before dispatch (9/9 answered via retry), kill mid-stream (stream marked
  interrupted, not retried), restart with new generation (fenced, 3/3 OK), remove
  from membership mid-stream (stream completes; 4/4 later requests avoid it),
  re-add (6/6), invalid membership file (last good set kept, 3/3).

### P1.5 diagnosis complete: see [P1.5 diagnosis](PHASE2_P15_DIAGNOSIS.md)

Measurement only (approved 2026-12-21). The worker engine loop's unconditional 1 ms
sleep (~4 ms actual) explains decode TPOT 6.1 vs 2.4 ms; chunk-32 prefill explains
long-prompt TTFT. Without the sleep and at chunk 128 (diagnostic), one worker matches
upstream (TTFT 15.4 vs 14.8 ms at 176 tokens, 42.5 vs 42.2 at 560; TPOT 2.37 vs 2.38).
Gateway hop and status rebuild are not material. Fixes proposed, none applied. *(Update: fixes A and C applied 2026-12-21; see the fixed-worker section.)*

### P1 complete (reduced): see [P1 report](PHASE2_P1_REPORT.md)

Stopped by user decision 2026-12-21 18:27. Valid runs: primary 77/80, overlap 63/100,
load 74/90, workloads 22/70 (indicative). Upstream `llama-server` is faster at every
measured load; the gap is mostly in the single-worker path. Prefix caching and
prefix-aware routing help at moderate-to-high overlap.

### P2 / P4 implementation (2026-12-21; user waived P2 design review for build + offline evaluation; user requested P4 batch)

- **P2 `ttft-aware` policy** (`gateway/internal/routing/ttft.go`): predicted TTFT =
  worker queue + reserved uncached tokens × rate + learned fixed overhead + bucketed
  EWMA prefill × uncached tokens + decode interference; margin (k × EWMA |error|) is a
  routing risk penalty only. Atomic reservations keyed by choice ID with generation,
  released once on first token / failure / cancel; orphan expiry; generation change
  resets estimates; stale hints fall back to least-loaded; censored failures.
  Existing policies unchanged. `scripts/cluster.py --policy ttft-aware`.
- **Offline evaluation** (`bench/p2_offline_eval.py`, `artifacts/phase2-p2/`): replays
  recorded P1 requests through a Python mirror of the estimator. It found two design
  defects, both fixed in Go and mirror: (1) margin fed back into its own error and
  diverged; (2) no fixed per-request overhead term (sequential TTFT ~85 ms regardless
  of cached tokens). After fixes, online MAE beats a running-median baseline in most
  cells (e.g. sequential 4.7 vs 12.9 ms, ours-one 15.2 vs 27.5 ms, round-robin
  11.9 vs 16.6 ms); prefix-only/prefix-load roughly tie (9.1/9.6 vs 9.2/9.9 ms).
  Three-worker cells are approximate (no worker identity in client records).
  **No live routing gain is claimed.**
- **P4 membership** (`gateway/internal/routing/membership.go`): `Membership`
  interface, static and reloadable file (`-workers-file`, 1 s poll, last good set on
  invalid input). Removing a worker drops its reservations/estimates; re-added workers
  are ineligible until probed; streams are never retried after output.
- **Tests**: gateway `go test -race` passes (routing + API), including 8 P2 unit
  tests, 4 membership tests and 4 API fault tests (retry before output, no retry after
  output, stale generation fenced, no reservation/in-flight leaks).
- *Update 2026-12-22:* real-backend P4 fault runs done (6/6 pass, see the fixed-worker
  section); P3 implemented and closed on 32/128; P2 live runs skipped by user decision.

### Phase 2 update (2026-12-21, historical)

**P1 explicitly approved on 2026-12-21:** limited fixed-configuration Metal
performance evaluation under the conditional contract. M1 remains **FAIL**;
P2/adaptive scheduling and release remain unauthorized. The initial host check
found 34% battery power, approximately 11.6 GiB swap use and a background process
near one CPU core. Timed benchmarks are blocked pending suitable conditions;
P1 harness/instrumentation and functional validation are in progress. Earlier
pending-approval statements below are historical.

P1 harness progress (2026-12-21): host gate (`bench/p1_host.py`), seeded traces
and alternating cell plans (`bench/p1_workloads.py`, JSONL trace CLI), pinned-upstream
Metal `llama-server` in `build-baseline-metal` (logs in `artifacts/phase2-p1/build/`),
`bench/upstream_pool.py` (1/3 matched servers; records argv, build flags, RSS, host
validity and unmatched behavior: chunk 32, slot reuse, native scheduling), and
`bench/dispatch.py` (measured round-robin/least-loaded pass-through, per-request
JSONL). `bench/run.py` gained `--trace`, `--arrival fixed|poisson|bursty`,
`--host-gate` and `--state`; use `--warmup 0` for cold cells. Unit suite: 29 passed.

Functional checks (invalid host, **not timing evidence**, in
`artifacts/phase2-p1/functional/`): trace -> runner -> dispatcher -> Metal upstream,
12/12 succeeded, dispatcher forward overhead max 0.22 ms; host gate labeled the run
invalid. Tokenizer/template audit (`bench/p1_token_audit.py`) on 32 plain,
multi-turn, mixed and shift requests: worker ChatML rendering equals upstream Jinja
rendering, token IDs equal, and gateway/upstream usage prompt_tokens equal, 32/32.

Blocked: timed runs require the host gate to pass (latest: AC present, thermal
nominal; swap ~11 GiB and background CPU from mediaanalysisd/BTLEServer fail).
Next: three-server memory-budget check and pilot accounting for review checkpoint 2.

Host-gate amendment (2026-12-21, user decision, before any P1 timing data): the
absolute 1,024 MiB swap baseline limit is removed because ~4.3 GiB swap persisted
after reboot. Baseline swap is recorded; swap growth over 64 MiB or any swapouts
during a run still invalidate it. All other thresholds are unchanged.
`bench/p1_runner.py` executes stage plans cell by cell with per-cell host gating;
functional runner check (invalid host, 8 requests/cell) passed for all 8 pilot targets.

Pilot attempt 2 (`artifacts/phase2-p1/runs/pilot/`, one repetition, 200 requests per
cell, **unstable pilot, no performance claim**): 3/8 cells ran, all 600 requests
succeeded; valid-host cells were ours-one and upstream-one. Sequential was invalidated
by an external `tar`/`fseventsd` burst during the run. All four three-worker cells
were skipped by the predeclared 6 GiB free+inactive memory gate (about 4.6 GiB
available), and the runner stopped after three consecutive skips. Attempt 1 measured
nothing (transient CPU spike at launch) and is preserved in `runs/pilot-aborted-1/`. That attempt is now in
`runs/pilot-partial-2/`.

Pilot attempt 3 (`artifacts/phase2-p1/runs/pilot/`, one repetition, 200 requests per
cell, **unstable pilot, no performance claim**): 8/8 cells ran, 1,600/1,600 requests
succeeded. One-worker cells (sequential, ours-one, upstream-one) are host-valid. The
five three-worker cells are recorded invalid only because the harness applied the
pre-start 6 GiB free-memory budget to snapshots taken with its own servers loaded;
swap did not grow (3,913.81 MiB before and after), no swapouts, pressure normal.
Those labels are left unchanged. Fixed for later runs: the free-memory budget is a
pre-start admission check only (`servers_running`), and the pre-run snapshot now
excludes owned server PIDs from background CPU. Unit suite: 30 passed.

Three-worker admission amendment (2026-12-21, user decision, during primary stage):
pre-start free+inactive budget lowered from 6 GiB to 4 GiB, based on measured
footprint only (peak 2.29 GiB for three workers plus gateway, 1.77 GiB for three
upstream servers, zero swap growth across all three-worker runs), not on latency
results. Swap growth, swapouts and memory pressure still invalidate runs. Primary
resumed with `--resume` (now reruns invalid-host cells) and `--auto-purge`.

P0.2 now supports a **proposed CONDITIONAL experimental decision**, awaiting
explicit approval and external review. The replay's first active divergence is
localized to layer-0 attention reduction on identical logical Q/K/V, with
quantized amplification past `1e-3` at layer 10. Held-out adapter/upstream logits
match exactly in 3,915 comparisons per CPU/Metal backend; Metal still changes
two of 51 generated trajectories across execution histories. All 51 F32
controls pass. Original M1 acceptance remains FAIL. P1/P2 have not started.
See [P0.2 decision](PHASE2_P02_DECISION.md),
[proposed contract](SERVING_CORRECTNESS_CONTRACT.md) and
[P1/P2 plan](P1_P2_EXECUTION_PLAN.md). The P0 snapshot below remains historical.

The Phase 2 audit established local Git baseline `b8391b7`, preserved historical
evidence and added independent upstream numerical reproducers and a validation
matrix. **P0 / M1 numerical acceptance remains blocked.** The original Q4 CPU
failure reproduces independently at max absolute error `0.882731437683`.
The passing dequantized-F32/F32-KV diagnostic configuration is not the serving
configuration. No existing milestone checkbox is cleared by these controls.
P1 baselines and P2/P3 optimizations have not started. See
[P0 report](PHASE2_P0_REPORT.md) and [Phase 2 plan](../PHASE2_PLAN.md).

The original PDF is not available in this session; the earlier statement above
describes the prior implementation session, not a fresh PDF review.
