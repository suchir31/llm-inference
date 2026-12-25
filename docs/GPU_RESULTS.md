# GPU results: 2x NVIDIA A40 (2026-12-25)

One RunPod pod with 2x A40. The 2-GPU pilot **PASSED** every check. The 2gpu matrix then
finished **42 of 42 runs** with status ok; one request in the whole matrix failed. This is the
first passing GPU scaling result for this system. It covers 1 and 2 GPUs only: **4 GPUs were
not tested**.

The 2026-12-23 RTX 4090 pilot stays on record as **FAIL** (client CPU 76.9%, limit 70%;
[GPU_PILOT_RTX4090_20261223.md](GPU_PILOT_RTX4090_20261223.md)). Its numbers come from different
hardware and older measurement settings; they are not combined with anything on this page.

Raw records: `artifacts/runpod-a40-20261225/` (traces excluded; they are regenerated from fixed
seeds). Pilot: `.../scale-cuda-pilot/` (`pilot_verdict.json`, `runs.jsonl`, `validate/`,
`calibration.json`). Matrix: `.../scale-cuda-2gpu/` (`runs.jsonl`, `summary.md`, `runs/<name>/`).
`...` = `artifacts/runpod-a40-20261225/llm-inference/artifacts`.

## Summary

- **Scaling, 1 → 2 GPUs (median output tok/s of 3 repeats):** ours **2.02x** at 8 requests per GPU
  and **1.98x** at 4. llama-server: 1.83x and 1.86x.
- **llama-server wins on latency.** It has the lower TTFT mean in all four matched cells (1 and 2
  GPUs, both loads), the ranges do not overlap, and its TTFT p50 is far lower. It also has the higher
  tok/s in three of the four cells (in two of them outside the repeat range). Our tok/s is higher
  only at 2 GPUs, 8 per GPU (134.2 vs 128.6), and that is inside the repeat range.
- **Routing at 2 GPUs: little or no clear gain.** At 8 per GPU, no prefix-aware policy beat
  round-robin on tok/s, TTFT mean or hit rate by more than the repeat range. At 4 per GPU,
  prefix-only and prefix-load raised the prefix-hit rate by 5 to 6 points (simulation predicted
  about 14 to 15) and lowered TTFT mean by 6 to 7% against round-robin. Against least-loaded, both
  prefix policies had a **worse** TTFT p95 at both loads (+5% to +19%).
- **Correctness on CUDA:** 0 of 2,961 adapter-vs-direct comparisons failed (max abs 0.0), on one A40
  (GPU 0).
- **One failed request** in 31,258 requests over the 42 runs (7,603 of them in the 12 adopted pilot
  runs, which had none): HTTP 429, cause unknown (below).
- **Not tested:** 4 GPUs (4-worker scaling, routing at 4 workers and its hotspots, Case A). See
  [GPU_2GPU_PLAN.md](GPU_2GPU_PLAN.md).

## Setup

| Item | Value | Source |
|---|---|---|
| Date | 2026-12-25; pilot preflight 19:48:35 UTC, matrix preflight 20:22:41 UTC, matrix done 21:00 UTC | `preflight.json` (both), `matrix-console.log` |
| GPUs | 2x NVIDIA A40, 46,068 MiB each, not MIG | `setup-console.log`, `preflight.json` |
| Driver, CUDA | 595.112.13; CUDA 13.2 (nvcc 13.2.86) | `setup-console.log` |
| CPU and RAM (container limits) | 16 CPUs, 100 GB RAM (host: 96 CPUs, 541 GB) | `setup-console.log` |
| Disk | **`/workspace` was not a separate volume** (container disk only). Risk accepted by the user for this session; results were copied to the Mac before the pod was stopped | pod check, 2026-12-25 |
| Code | bundle `c75ba62` (main `872b8c1` plus the estimate fix below); llama.cpp `e1c548b6` | `llm-inference/MANIFEST` |
| Model | SmolLM2-1.7B-Instruct Q4_K_M, SHA-256 `decd2598…4f33` | `preflight.json` |
| Workload | Case B: 24 prefix groups, Zipf 1.2, about 1,000-token shared prefix; mean prompt 1,108 to 1,112 tokens (gateway count); 16 output tokens (`max_tokens`); one tenant per group | `bench/scale_cuda.py` (`CASES`), `runs.jsonl` (`prompt_tokens_mean`), run `manifest.json` |
| Run settings | closed loop, 60 s of steady load per run (60.1 to 61.5 s measured), 3 repeats, client in `ceil(concurrency/4)` processes; one worker or one llama-server per GPU | `runs.jsonl` (`load_s`) |
| Our serving config | chunk 32, budget 128, 8 slots per worker, 4 retained prompts; gateway admission: max-active = workers x 8, max-queue 16, tenant-limit 16 | run `state.json`, `front.log` |
| llama-server | pinned upstream, `--cache-ram 8192`, least-loaded dispatch | `bench/scale_cuda.py` |
| Calibration (this pod, measured once before the matrix) | prefill 5.449 tokens/ms, load penalty 25.32 ms | `scale-cuda-pilot/calibration.json`; adopted by the matrix (`matrix-console.log`) |

Commands (on the pod, from the extracted bundle):

```sh
scripts/setup_cuda_host.sh 2>&1 | tee /workspace/setup-console.log
source .tools/env.sh
python3 bench/scale_cuda.py pilot 2>&1 | tee /workspace/pilot-console.log
python3 bench/scale_cuda.py all --mode 2gpu 2>&1 | tee /workspace/matrix-console.log
```

### The first pilot attempt was refused (script fix `c75ba62`)

The first `scale_cuda.py pilot` (bundle `872b8c1`) stopped at its pre-run estimate, before any
build or run (`pilot-console-refused.log`):

```
runs: 12 (3 reps, 60 s of load each); run time 0.40 h + setup 0.9 h = wall 1.30 h
GPU-hours on one 2-GPU host (all 2 billed throughout): 2.6 (budget 2.0)
STOP: estimate 2.6 GPU-hours exceeds the remaining budget of 2.0
```

The pilot's GPU-hour cap is 2 GPUs x its 60-minute limit = 2.0. The estimate charged the full
matrix's setup assumption (0.9 h) to the pilot, so every 3-repeat pilot with 60 s runs was
refused. The Mac dry run skips this guard, so the tests did not catch it. The fix gives the pilot
its own setup assumption (the 2026-12-23 pod's pilot stages took 6 to 8 minutes):

```diff
@@ -100,6 +100,7 @@ CLIENT_SLOTS_PER_PROCESS = 4  # run.py --processes = ceil(concurrency / 4)
 TRACE_REQ_S_PER_WORKER = {'B': 30, 'A': 80}
 SETUP_H = 0.9         # preflight + model download + two CUDA builds + validation + calibration (assumed)
 SETUP_H_AFTER_PILOT = 0.15  # same host after the pilot: incremental builds, validation; calibration adopted
+PILOT_SETUP_H = 0.25  # pilot before its runs: preflight, model, builds, validate, calibrate (2026-12-23 pod: 6-8 min)
 
 
 class Cfg:
@@ -225,7 +226,7 @@ def pilot_runs_adoptable(c, routing_flags=None):
 
 
 def estimate(c):
-    used = pilot_gpu_hours_here(c); setup = SETUP_H_AFTER_PILOT if used else SETUP_H
+    used = pilot_gpu_hours_here(c); setup = SETUP_H_AFTER_PILOT if used else (PILOT_SETUP_H if c.pilot else SETUP_H)
     adopt = pilot_runs_adoptable(c)
     xs = [x for x in cells(c) if name(x) not in adopt]; run_h = sum(run_seconds(c, x) for x in xs) / 3600; wall_h = run_h + setup
     if c.two:
```

It changes only the pre-run estimate in `estimate()`, for the pilot only. It does not change any
pass rule, limit or measurement: `pilot_checks` and `pilot_verdict` (0 integration failures, all
runs ok with 0 failed requests, scaling >= 1.7x, each client process and the gateway < 70% of a
core, done within 60 minutes measured from preflight), the run settings and the CPU measurement are
untouched. The 2gpu matrix already used `SETUP_H_AFTER_PILOT` and is unaffected. Unit tests: 64 pass.

## Pilot: PASS

Rule fixed 2026-12-22, measurement settings fixed 2026-12-23. Source:
`scale-cuda-pilot/pilot_verdict.json`, `runs.jsonl`, `validate/summary.json`.

| Check | Value | Limit | Result |
|---|---|---|---|
| Adapter-vs-direct integration failures | 0 of 2,961 (max abs 0.0) | 0 | ok |
| All runs ok, 0 failed requests | 12 of 12 runs ok; 7,603 of 7,603 requests | all ok, 0 failed | ok |
| Ours 2-worker tok/s / 1-worker (median of 3) | **2.02x** (66.6 → 134.2 tok/s) | >= 1.7x | ok |
| Client CPU, each client process | max **2.3%** of a core over the 12 runs (total over the client processes: max 8.9%; coordinating parent: max 1.1%) | < 70% | ok |
| Gateway / dispatcher CPU | max 12.7% (our gateway), 6.1% (llama-server dispatcher) | < 70% | ok |
| Done within 60 min of preflight | 26.8 min | <= 60 min | ok |

llama-server scaled 1.83x (70.3 → 128.6 tok/s). CPU is read from `/proc/<pid>/stat` over the load
period only.

**Correctness on CUDA (A40):** `validate` ran on one A40 (GPU 0, `CUDA_VISIBLE_DEVICES=0`) of the
two. 0 of 2,961 adapter-vs-direct integration comparisons failed, max abs 0.0 (hard gate). Strict
serving comparisons: 38 of 51 fail (reported, not gated; the RTX 4090 run had 37). The matrix
repeated `validate` on the same pod with identical results (`scale-cuda-2gpu/validate/summary.json`).

## Scaling and load: 1 and 2 GPUs, ours vs llama-server

Median of 3 repeats, (min to max) over the repeats. Ours uses least-loaded routing; llama-server
uses least-loaded dispatch. "Failed" = failed requests summed over the 3 repeats. Source:
`scale-cuda-2gpu/runs.jsonl` (matches `summary.md`). The 8-per-GPU rows are the pilot's runs,
adopted by the matrix.

| GPUs | Requests per GPU | System | Repeats ok | Output tok/s | TTFT mean ms | TTFT p95 ms | TTFT p50 ms | TPOT p50 ms | Prefix-hit rate | Failed |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8 | ours | 3/3 | 66.6 (65.9–69.3) | 867 (825–874) | 1345 (1317–1352) | 1180 | 23.43 | 30% | 0 |
| 1 | 8 | llama-server | 3/3 | 70.3 (61.6–71.3) | 530 (511–611) | 1312 (1224–1474) | 297 | 61.20 | 80% | 0 |
| 2 | 8 | ours | 3/3 | 134.2 (129.3–136.7) | 862 (843–898) | 1375 (1372–1398) | 1126 | 23.07 | 30% | 0 |
| 2 | 8 | llama-server | 3/3 | 128.6 (120.3–134.3) | 559 (509–606) | 1443 (1340–1468) | 314 | 68.12 | 80% | 0 |
| 1 | 4 | ours | 3/3 | 64.5 (62.6–64.9) | 420 (414–435) | 648 (647–658) | 584 | 15.72 | 32% | 0 |
| 1 | 4 | llama-server | 3/3 | 73.8 (72.1–74.9) | 341 (339–351) | 618 (594–625) | 342 | 9.83 | 83% | 0 |
| 2 | 4 | ours | 3/3 | 127.5 (125.6–129.3) | 427 (423–437) | 781 (712–815) | 532 | 15.04 | 32% | 0 |
| 2 | 4 | llama-server | 3/3 | 137.5 (134.2–139.5) | 361 (360–372) | 658 (611–666) | 355 | 18.32 | 83% | 0 |

Scaling 1 → 2 GPUs (medians): ours 2.02x (8 per GPU) and 1.98x (4 per GPU); llama-server 1.83x
and 1.86x.

**Where llama-server wins:**
- TTFT mean, all four cells, outside the repeat range (for example 530 vs 867 ms at 1 GPU, 8 per GPU).
- TTFT p50, all four cells, by a wide margin (297 to 355 ms vs 532 to 1,180 ms).
- TTFT p95 at 4 per GPU (618 vs 648 ms at 1 GPU; 658 vs 781 ms at 2 GPUs), outside the range. At 8 per GPU the p95 ranges overlap.
- Output tok/s at 4 per GPU (73.8 vs 64.5 and 137.5 vs 127.5), outside the range, and at 1 GPU,
  8 per GPU (70.3 vs 66.6), inside the range.
- TPOT p50 at 1 GPU, 4 per GPU (9.83 vs 15.72 ms).
- Prefix-hit rate: 80% to 83% vs our 30% to 32%. llama-server's count includes prompts restored
  from its RAM cache.

**Where ours is ahead:** tok/s and TTFT p95 at 2 GPUs, 8 per GPU (134.2 vs 128.6 tok/s, 1375 vs
1443 ms, both inside the repeat range, so not a clear win); TPOT p50 at 8 per GPU (about 23 vs 61 to 68 ms) and at 2 GPUs, 4 per GPU (15.04
vs 18.32 ms); scaling ratio (2.02x and 1.98x vs 1.83x and 1.86x).

## Routing at 2 GPUs (ours only)

Median (min to max) over 3 repeats. Source: `scale-cuda-2gpu/runs.jsonl`. "vs RR" = change of the
median against round-robin at the same load; **bold** = the two policies' repeat ranges do not
overlap.

| Per GPU | Policy | Output tok/s | TTFT mean ms | TTFT p95 ms | TTFT p50 ms | TPOT p50 ms | Prefix-hit rate | Failed | TTFT mean vs RR | TTFT p95 vs RR |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | round-robin | 130.8 (125.1–138.4) | 890 (833–941) | 1793 (1659–1817) | 890 | 22.74 | 31% (26–35%) | 0 | — | — |
| 8 | least-loaded | 134.2 (129.3–136.7) | 862 (843–898) | 1375 (1372–1398) | 1126 | 23.07 | 30% (28–32%) | 0 | −3% | **−23%** |
| 8 | prefix-only | 138.5 (136.8–146.5) | 824 (776–841) | 1449 (1435–1461) | 1071 | 23.30 | 34% (33–37%) | 0 | −7% | **−19%** |
| 8 | prefix-load | 132.3 (130.4–132.4) | 889 (884–896) | 1592 (1583–1616) | 1086 | 22.70 | 30% (30–31%) | **1** | −0% | **−11%** |
| 4 | round-robin | 122.4 (120.4–124.5) | 444 (433–450) | 938 (921–943) | 449 | 16.31 | 32% (31–34%) | 0 | — | — |
| 4 | least-loaded | 127.5 (125.6–129.3) | 427 (423–437) | 781 (712–815) | 532 | 15.04 | 32% (31–33%) | 0 | −4% | **−17%** |
| 4 | prefix-only | 130.9 (129.2–139.0) | 412 (379–417) | 871 (859–873) | 452 | 15.39 | 37% (37–43%) | 0 | **−7%** | **−7%** |
| 4 | prefix-load | 129.8 (129.0–132.3) | 419 (411–420) | 926 (896–939) | 431 | 14.62 | 38% (37–38%) | 0 | **−6%** | −1% |

**Which differences are within the repeat range** (the two policies' min-to-max ranges overlap):

- **8 per GPU, against round-robin:** every tok/s, TTFT mean and hit-rate difference is within the
  range, for all three policies. Only TTFT p95 is outside: least-loaded −23%, prefix-only −19%,
  prefix-load −11%.
- **8 per GPU, against least-loaded:** prefix-load is within the range on tok/s, TTFT mean and hit
  rate, and **worse** on TTFT p95 (+16%, outside). Prefix-only is outside the range on all four:
  tok/s +3%, TTFT mean −4.5%, hit rate +4 points, and TTFT p95 +5% (worse).
- **4 per GPU, against round-robin:** outside the range for prefix-only and prefix-load on tok/s (+7%,
  +6%), TTFT mean (−7%, −6%) and hit rate (+5, +6 points), and for prefix-only on TTFT p95 (−7%).
  Prefix-load's TTFT p95 (−1%) is within the range. Least-loaded: tok/s +4% and TTFT p95 −17% outside;
  TTFT mean and hit rate within.
- **4 per GPU, against least-loaded:** prefix-only and prefix-load are within the range on tok/s,
  outside on hit rate (+5, +6 points) and TTFT mean (−4%, −2%), and **worse** on TTFT p95 (+12%,
  +19%, outside).

So prefix-aware routing on 2 GPUs gave **little or no clear gain**: no clear gain at 8 per GPU, a
small one at 4 per GPU (hit rate +5 to 6 points, TTFT mean −6 to −7% against round-robin, −2 to
−4% against least-loaded), and a worse TTFT p95 than least-loaded at both loads. The hit-rate gain
is well below the simulation's prediction for 2 workers (round-robin 46% to 48%, prefix policies
55% to 61%; [GPU_2GPU_PLAN.md](GPU_2GPU_PLAN.md)). Three repeats per cell; these are small
samples. Nothing here says anything about 4 or more workers, where hotspots matter.

## The failed request

| Item | Value |
|---|---|
| Run | `B-w2-c16-ours-prefix-load-r2` (2 GPUs, 8 per GPU, prefix-load, repeat 3) |
| Request | id 355 of 891, sent 23.8 s into the load period by client process 3; tenant `bench-g17` |
| Error | HTTP **429** from our gateway after 13 ms; no tokens |
| Source | `.../runs/B-w2-c16-ours-prefix-load-r2/run/requests.jsonl` |

**Cause unknown.** The saved logs do not record why it was rejected: the gateway log (`front.log`)
has only its two start-up lines, and the two worker logs have no rejection entries. What the logs
do show:

- The gateway's own admission did not reject it for lack of room. Its limits were max-active 16,
  max-queue 16, tenant-limit 16 (`front.log`). From the client's records, 15 other requests were in
  flight, and only 1 of them was from tenant `bench-g17` (tenant from the trace, regenerated from its
  seed; all 891 prompts match by SHA-256). The request was sent 0.2 ms after another completed.
- The other code path that returns 429 is a worker rejection (a worker refuses a 13th stream, or its
  scheduler refuses the request) on both the first attempt and the gateway's one retry, passed on
  by the gateway. The logs neither confirm nor rule this out.

**Does the run count as ok?** Yes, under the existing rules. A matrix run's status is `ok` when the
client finished and its trace did not run out (`bench/scale_cuda.py`, run stage); failed requests are
counted and reported (the "failures" column of `summary.md`), not used to drop a run. The
zero-failed-requests rule belongs to the pilot verdict, and the pilot had 0 failures. The run is
kept, not rerun.

## Not tested

- **4 GPUs:** 4-worker scaling, routing at 4 workers (including hotspots) and Case A, 42 of the full
  84 runs. A 2-GPU result says nothing about them.
- Other GPU models; the RTX 4090 result is a separate, failed pilot.
- Any routing policy on GPUs other than round-robin, least-loaded, prefix-only and prefix-load
  (`ttft-aware` stays offline only).
