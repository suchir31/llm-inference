# P7 final report (DRAFT, 2026-12-23; GPU section updated 2026-12-25)

> **Update 2026-12-25:** a 2x A40 session passed the GPU pilot and ran the 2gpu matrix (42/42
> runs). Sections Summary, 1, 3 and 7 now include it; details in [GPU_RESULTS.md](GPU_RESULTS.md)
> (raw records `artifacts/runpod-a40-20261225/`). The RTX 4090 pilot below stays FAIL.

> Draft for review. Written from committed evidence only: every source named below is committed
> on main (merged 2026-12-23, `261a298`). The cited artifact files were committed with this report, unchanged;
> before that they existed only locally. Nothing was re-measured for this report, except the
> Python unit tests (item in section 6), which were rerun on `78ae01e` as requested. Every number
> was rechecked against its source on 2026-12-23 (Appendix B).

## Summary

- **Not release-ready. Open before release:** (1) a clean-checkout reproduction has not been
  done; (2) no external review. The work branches were merged into main on 2026-12-23 (`261a298`);
  the M1 diagnostic branches are evidence only, tagged `m1-diag-kernel-paths` and
  `m1-diag-metal-paths`, not merged. **M1 is an accepted known limit and still FAIL**: the strict
  numerical test stays strict and in the suite (user decision 2026-12-23).
- **Upstream `llama-server` is faster than this system on the measured Apple host** in every
  matched primary comparison and at every closed-loop load level.
- **Prefix-aware routing is better than load-only routing inside our own system** across three
  Metal workers sharing one GPU. This is a comparison inside our system, not against llama-server.
- **CUDA, 2x A40 (2026-12-25): pilot PASS.** Scaling 1 → 2 GPUs: ours 2.02x (8 requests per GPU)
  and 1.98x (4 per GPU), llama-server 1.83x and 1.86x; 42/42 matrix runs ok, 1 failed request
  (HTTP 429, cause unknown). **llama-server wins on latency** (lower TTFT mean in all four matched
  cells). **Routing on 2 GPUs: little or no clear gain.** Correctness 0 of 2,961 on one A40.
  **4 GPUs not tested.**
- **CUDA, 2x RTX 4090 (2026-12-23): pilot FAIL** on client CPU (76.9%, limit 70%); its single
  scaling measurement (1.88x) is not a passing result. Correctness 0 of 2,961 on one RTX 4090.
- **Reliability:** 6/6 real-worker fault tests pass; a 7-hour overnight soak passed its checks on a
  host under memory pressure.
- `ttft-aware` routing is experimental: offline estimator error only, **no live routing result**.

## 1. Correctness

| Result | Value | Source |
|---|---|---|
| Adapter vs direct upstream llama.cpp logits (held-out, P0.2) | 3,915/3,915 equal on CPU and 3,915/3,915 on Metal | `docs/PHASE2_P02_DECISION.md` |
| **M1 strict test (1-token vs 32-token prefill, limit 1e-3)** | **FAIL**: max abs 0.882731 in both the CPU and the Metal build (the test runs with 0 GPU layers, so both are CPU results) | `artifacts/merge-tests/real-cpu.log`, `artifacts/merge-tests/real-metal.log` (`REAL_LOGITS_MAX_ABS 0.882731`) |
| Same comparison with full Metal offload (99 GPU layers) | 0.032097 (max abs 0.032096862793, chunk 1 vs reference chunk 32) | `artifacts/phase2-p0-evidence.tar.gz`: `phase2/matrix.csv`, configuration `metal-native` (`gpu_layers_requested 99` in `phase2/metal-native/matrix.jsonl`) |
| Trajectories changed by batch/cache history (held-out, 51) | 17/51 CPU, 2/51 Metal; 51/51 high-precision controls pass | `docs/NUMERICAL_INVESTIGATION.md` |
| CUDA correctness gate (rule fixed 2026-12-22: 0 adapter-vs-direct failures) | **0 of 2,961** failed, max abs 0.0. Ran on **one RTX 4090 (GPU 0) of a two-GPU pod**, SmolLM2-1.7B Q4_K_M, 4 retained prompts; one run | result: `artifacts/runpod-rtx4090-20261223/llm-inference/artifacts/scale-cuda-pilot/validate/summary.json`; GPU 0 only: `bench/scale_cuda.py` at bundle commit `096ea66` (`validate` sets `CUDA_VISIBLE_DEVICES=0`) |
| CUDA strict serving comparisons (reported, not gated) | 37 of 51 fail | same `summary.json` (`serving_strict_failures`) |
| CUDA correctness gate, A40 (2026-12-25) | **0 of 2,961** failed, max abs 0.0, on one A40 (GPU 0) of a 2x A40 pod; strict serving comparisons 38 of 51 fail (reported, not gated) | `artifacts/runpod-a40-20261225/llm-inference/artifacts/scale-cuda-pilot/validate/summary.json` |

**M1 is an accepted known limit and still FAIL** (user decision 2026-12-23,
`docs/IMPLEMENTATION_STATUS.md`). It reproduces in upstream llama.cpp alone. Causes, from
diagnostic builds (one fixture, model and machine; `docs/NUMERICAL_INVESTIGATION.md`): llama.cpp
selects different kernels by batch size.
- **CPU:** the i8mm two-row Q4_K/Q6_K kernel alone reproduces a failure. With those accelerated
  paths off, 1 vs 2–56 tokens is exact, but **at 64+ tokens tiled flash attention gives 1.0876**,
  which drops to 0 when flash attention is forced non-tiled and returns when tiling is restored
  (`docs/NUMERICAL_INVESTIGATION.md`, lines 15–18; raw results on `diag/m1-metal-paths` @ `60af19d`).
- **Metal:** MMA (2–16 tokens), mul_mm on the tensor API (> 16) and the flash-attention vec/non-vec
  switch at 20 tokens; each alone exceeds 1e-3. Forcing the 1-token kernels everywhere gives 0
  difference at every size tested, but 128-token Metal prefill drops from 12,267 to 1,616 tok/s
  (7.6x) and 36/51 held-out strict comparisons still fail (baseline 38/51), so it is not used
  (`docs/NUMERICAL_INVESTIGATION.md`; raw results on `diag/m1-kernel-paths` @ `6efe922` and
  `diag/m1-metal-paths` @ `60af19d`, committed and tagged `m1-diag-kernel-paths` /
  `m1-diag-metal-paths`, not merged).

## 2. Mac performance (Apple M5, 16 GiB, Metal, SmolLM2-135M Q4_K_M)

Fixed worker (P1.5 fixes A/C), 4 retained prompts, closed loop, concurrency 4 (sequential: 1),
50% shared prefix, cold cache. 3 valid runs x 200 requests per row, 0 failed requests. Medians;
run-level bootstrap 95% CI. llama-server ran with `--cache-ram 0`. Source:
`artifacts/phase2-p1-fix/summary.md` (primary stage).

| System | Workers | Routing | TTFT p50 ms (95% CI) | TPOT p50 ms | Output tok/s |
|---|---|---|---|---|---|
| Ours, sequential | 1 | — | 55.2 (55.0–55.2) | 2.48 | 234.3 |
| Ours | 1 | — | 64.3 (63.7–65.7) | 5.19 | 524.2 |
| Ours | 3 | round-robin | 96.9 (95.7–97.8) | 6.16 | 419.4 |
| Ours | 3 | least-loaded | 73.4 (73.2–79.5) | 5.49 | 456.4 |
| Ours | 3 | prefix-only | 63.1 (60.6–64.6) | 5.37 | 502.0 |
| Ours | 3 | prefix-load | 62.9 (61.9–64.8) | 5.42 | 502.3 |
| **llama-server** | 1 | — | **22.5 (22.5–23.3)** | **4.20** | **785.9** |
| **llama-server pool** | 3 | least-loaded | **30.4 (29.8–31.1)** | **4.93** | **626.1** |

**Where llama-server was faster: every matched row.** (The sequential row has no llama-server
counterpart at concurrency 1 in this table.)
- One llama-server vs one of our workers: TTFT p50 22.5 vs 64.3 ms, TPOT 4.20 vs 5.19 ms,
  785.9 vs 524.2 tok/s (table above).
- Three-process pools: llama-server 30.4 ms TTFT p50 and 626.1 tok/s; our best (prefix-load)
  62.9 ms and 502.3 tok/s (table above). The same holds in all 4 primary cells (cold/warm x
  concurrency 1/4) of the source file.
- Load sweep (original P1 worker, before fixes A/C; our prefix-load with 3 workers vs 3
  llama-servers, warm): llama-server has the lower TTFT p50 and higher tok/s at every closed-loop
  level from concurrency 1 to 32. Example, concurrency 8: TTFT p50 **84.9 ms (ours) vs 39.0 ms
  (llama-server)**; **641 tok/s (ours) vs 951 tok/s (llama-server)**. The concurrency-32 cell is not
  like-for-like (our gateway rejected 51% under the old per-tenant limit). Source:
  `docs/PHASE2_P1_REPORT.md` (load sweep). The raw runs (`artifacts/phase2-p1/`, 206 MB) are local
  only, not committed.

Inside our system, prefix-aware routing lowered TTFT p50 by 35% vs round-robin (62.9 vs 96.9 ms)
and 14% vs least-loaded (62.9 vs 73.4 ms) (table above). Three of our workers do not beat one here:
all three share one GPU.

## 3. GPU results (CUDA) and their limits

### 3a. 2x A40, 2026-12-25: pilot PASS, 2gpu matrix 42/42 runs

Full write-up, tables with repeat ranges, and limits: [GPU_RESULTS.md](GPU_RESULTS.md). Source:
`artifacts/runpod-a40-20261225/llm-inference/artifacts/` (`scale-cuda-pilot/pilot_verdict.json`,
`scale-cuda-2gpu/runs.jsonl`). Bundle `c75ba62`; driver 595.112.13, CUDA 13.2; 16 CPUs and 100 GB RAM
(container limits); `/workspace` was not a separate volume (risk accepted by the user).

- **Pilot PASS**, every check: 0 of 2,961 integration failures; 12/12 runs ok, 0 failed requests;
  ours 2.02x (limit >= 1.7x); client CPU max 2.3% of a core per process and gateway max 12.7%
  (limit 70%); 26.8 min (limit 60). The first attempt was refused by a pre-run estimate bug, fixed
  in `c75ba62` (estimate only; no pass rule, limit or measurement changed).
- **Scaling 1 → 2 GPUs** (median tok/s of 3 repeats): ours 2.02x and 1.98x, llama-server 1.83x and
  1.86x.
- **llama-server wins on latency:** lower TTFT mean in all four matched cells (outside the repeat
  range), much lower TTFT p50, higher tok/s in three of four cells. Ours has the higher tok/s only at
  2 GPUs, 8 per GPU (134.2 vs 128.6, inside the repeat range).
- **Routing at 2 GPUs: little or no clear gain.** None at 8 per GPU beyond the repeat range on tok/s,
  TTFT mean or hit rate; at 4 per GPU, prefix-aware routing raised the hit rate by 5 to 6 points and
  lowered TTFT mean by 6 to 7% against round-robin, and its TTFT p95 was worse than least-loaded's at
  both loads.
- **1 failed request** of 31,258 (HTTP 429 in `B-w2-c16-ours-prefix-load-r2`): cause unknown; the run
  counts as ok under the existing rules.
- **Not tested: 4 GPUs** (4-worker scaling, routing at 4 workers and hotspots, Case A).

### 3b. 2x RTX 4090, 2026-12-23: pilot FAIL

One RunPod pod, 2x RTX 4090 24 GB (not the planned L4), driver 595.112.13, CUDA 13.2, 35 vCPUs and
83 GB RAM (container limits), bundle `096ea66`, `bench/scale_cuda.py pilot`
(`artifacts/runpod-rtx4090-20261223/README.md`). About 29 min and about $0.90 (estimate,
`docs/GPU_PILOT_RTX4090_20261223.md`).

- **CUDA build:** ok (`artifacts/runpod-rtx4090-20261223/pilot-console.log`: `build ok`).
- **CUDA correctness:** 0 of 2,961 adapter-vs-direct failures, on one RTX 4090 (GPU 0) of the pod
  (section 1).
- **RTX 4090 scaling: measured once (1.88x) in a pilot that FAILED its client CPU limit; no passing
  scaling result on RTX 4090** (the passing result is the A40's, 3a). The pilot verdict is **FAIL**: client CPU 76.9% of one core in the 2-worker run
  of our system, against a limit of 70% (`.../scale-cuda-pilot/pilot_verdict.json`). Not rerun in
  this release. All pilot checks and the four runs are in Appendix A.
- At the time (2026-12-23) the fixed multi-process client, the 2gpu matrix and routing on GPUs were
  not tested; all three were then run on the A40 (3a). 4-GPU scaling remains not tested. The routing
  expectations in `docs/ROUTING_WORKLOAD_PLAN.md` are simulation only.

## 4. Reliability

| Result | Value | Source |
|---|---|---|
| Real-worker fault tests (3 Metal workers) | 6/6 pass: kill before dispatch, kill mid-stream, restart with new generation, remove mid-stream, re-add, invalid membership file | `artifacts/phase2-p4/real-faults.json` (`all_passed: true`) |
| Gateway capacity, fake workers, 4 workers at 500 tok/s | 91.36 / 91.20 / 91.33% of ideal (median 91.33%), 234/234 requests in each rep | `artifacts/bottleneck-merge-gate/results.json` |

**Overnight soak: PASS, with a memory warning.** Merged build `beb0327`, 3 Metal workers, chunk
32/128 (`docs/IMPLEMENTATION_STATUS.md`). Source: `artifacts/phase2-p6/soak-overnight-merged/check.json`
and `windows.jsonl`.

- 2026-12-22 23:01:59 to 2026-12-23 06:02:29 local (`docs/IMPLEMENTATION_STATUS.md`); 214 windows;
  64,200 requests; 0 failures; 0 run errors (`check.json`).
- RSS growth: workers −0.68%, −0.76%, −0.80%; gateway −4.69% (limit 10%) (`check.json`).
- TTFT p50 drift: at most +5.5% (short prompts; medium +2.0%, long −0.6%; limit 25%)
  (`check.json`).
- Drained to 0 active / 0 queued on the gateway and every worker (`check.json`).
- **Memory warning:** host memory pressure was at level 2 ("warning") in 191 of 214 windows and
  level 1 in 23; swap peaked at 17,358 MiB (`windows.jsonl`, `sample.memory_pressure`,
  `sample.swap_used_mib`). The host has 16 GiB RAM and other applications were running, so the
  soak is reliability evidence, not a controlled performance result. No fault windows were
  injected (0 in `windows.jsonl`).

## 5. Experimental: `ttft-aware` routing

Offline only. On fixed-worker data the estimator's mean absolute error beats a naive running
median in every cell (e.g. sequential 1.9 vs 6.1 ms; round-robin 8.8 vs 15.0 ms). Source:
`artifacts/phase2-p2/offline-eval-fixed-worker.json`. **Live runs were skipped (user decision
2026-12-22); no live routing gain is claimed.**

## 6. Verification counts

| Suite | Result | Source |
|---|---|---|
| Deterministic C++ | 28 passed, 0 failed | `artifacts/merge-tests/cpp.log` |
| Real-model C++ | 29 passed, 1 failed (M1, expected) | `artifacts/merge-tests/real-cpu.log` |
| Go gateway, race detector | 39 top-level tests plus 2 subtests passed, 0 failed (run at `c8aae3c`; `gateway/` is identical at `78ae01e`) | `artifacts/go-race-verify-2026-12-23.log` |
| ASan/UBSan, TSan | 28/28 and 28/28 | `artifacts/merge-tests/asan-direct.log`, `artifacts/merge-tests/tsan-direct.log` |
| Python harness unit tests | 64 passed, 0 failed, on a clean checkout of `78ae01e` (rerun 2026-12-23) | `artifacts/python-unit-78ae01e-2026-12-23.log` |

## 7. Known limits

- M1 strict test FAIL (accepted known limit for this release).
- llama-server is faster on the Apple host.
- **GPU:** 1 and 2 GPUs measured only on A40 (pilot PASS); **4 GPUs not tested**. llama-server
  wins on latency there too; routing on 2 GPUs showed little or no clear gain; 1 failed request
  (cause unknown). The RTX 4090 pilot stays **FAIL** (1.88x measured once, not a passing result).
- **Not tested:** Docker execution (Docker absent on the host); network partitions; repeated
  failure sweeps; multi-host.
- Outputs can vary with batching and cache history.
- Retained prompts fixed at 4 (8 not accepted, cause not established, `docs/RETAINED_PROMPTS.md`).
- Single host; no TLS or authenticated tenancy; no KV replication or stream resume.
- Small samples (3 runs per cell; p99 unstable).
- An early CPU matched comparison (2 runs x 24 requests, `docs/MEASURED_RESULTS.md`) predates the
  matched P1 campaign and is not used for any comparison claim.

## Appendix A. GPU pilot detail (FAILED pilot; do not quote as a result)

Source: `artifacts/runpod-rtx4090-20261223/llm-inference/artifacts/scale-cuda-pilot/pilot_verdict.json`
and `artifacts/runpod-rtx4090-20261223/pilot-console.log`.

| Pilot check (rule fixed 2026-12-22) | Result |
|---|---|
| CUDA build | ok |
| 0 adapter-vs-direct integration failures | ok: 0 of 2,961 (one RTX 4090, GPU 0) |
| All runs ok, 0 failed requests | ok: 4 of 4 runs, 800 of 800 requests |
| Ours 2-worker tok/s ≥ 1.7x 1-worker | 1.88x (146 → 275 tok/s); llama-server 2.25x |
| **Client CPU < 70% of one core** | **FAIL: 76.9%** (2-worker run of our system) |
| Gateway/dispatcher CPU < 70% | 8.0% and 0.0% (1 s `ps` resolution; rounding, not measurement) |
| Done within 60 min | ok: 11.1 min |

The four runs (Case B, one repetition each):

| Workers | System | TTFT mean ms | TTFT p95 ms | tok/s | Prefix-hit rate |
|---|---|---|---|---|---|
| 1 | ours, least-loaded | 388.0 | 630.1 | 146.2 | 30% |
| 1 | llama-server | 767.5 | 2,872.9 | 57.9 | 72% |
| 2 | ours, least-loaded | 409.5 | 755.7 | 274.9 | 30% |
| 2 | llama-server, least-loaded | 817.7 | 2,583.9 | 130.4 | 61% |

**These rows must not be quoted as a win for our system.**
- They come from a pilot that FAILED its client CPU limit. Each is one repetition of a fixed
  200 requests lasting 6.5–34.6 s (`docs/GPU_PILOT_RTX4090_20261223.md`); client CPU covered the whole client process tree, including
  start-up and sampling. They were not run with the measurement settings approved afterwards
  (60 s load, 3 repetitions, multi-process client), and they apply to RTX 4090 only.
- **Our prefix-hit rate was lower:** 30% vs llama-server's 72% (1 worker) and 61% (2 workers).
- **llama-server's slowdown in these runs was not investigated.** Its TPOT p50 was 53.5 ms
  (1 worker) and 28.6 ms (2 workers) vs 10.92 and 10.68 ms for ours (`pilot-console.log`). This contrasts
  with the Mac, where llama-server was faster in every matched row; the cause is unknown.
- Limits write-up: `docs/GPU_PILOT_RTX4090_20261223.md`.

## Appendix B. Number check (2026-12-23)

Every number in this report was compared with its source file on 2026-12-23. **Mismatches: none.**
Notes:
- 0.032097 (earlier draft: "not re-checked") is confirmed in the raw P0 archive: 0.032096862793.
- Values are rounded from the sources: hit rates 0.297/0.722/0.301/0.613; swap 17,357.5 MiB; TPOT
  53.48/28.64 ms; RSS growth −0.680/−0.756/−0.796/−4.690%; TTFT drift +5.50/+1.95/−0.59%.
- The "about 29 min, about $0.90" pod figures are estimates from the write-up, not from a bill.
- The Go log was recorded at `c8aae3c`; `git diff c8aae3c 78ae01e -- gateway` is empty.
- Corrections from the earlier draft: CUDA correctness ran on one GPU of the pod (not "on 2x RTX
  4090"); Go tests counted as 39 top-level plus 2 subtests (not "41 results"); the Python count
  now has a committed log (it was cited from a commit message); 12 cited artifact files were
  local only and are now committed.
