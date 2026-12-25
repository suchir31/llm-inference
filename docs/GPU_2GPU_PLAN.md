# 2-GPU session plan (written 2026-12-23, before any 2-GPU run)

> **Run on 2x A40, 2026-12-25:** pilot PASS, then `scale_cuda.py all --mode 2gpu`, 42/42 runs.
> Results: [GPU_RESULTS.md](GPU_RESULTS.md). This plan was written before the run and is unchanged
> below; the simulated predictions in it are not results. (Earlier note, 2026-12-23: "Not run; no
> more GPU runs for this release", replaced by the user's decision for the A40 session.)

The GPU session uses **one pod with 2 GPUs**, not 4. Unchanged: engine and gateway code, pass
rules and thresholds, 60 s of load per run, 3 repetitions, and the measurement settings in
[GPU_PILOT_RTX4090_20261223.md](GPU_PILOT_RTX4090_20261223.md). One worker (or one llama-server)
per GPU. Two workers are never placed on one GPU to imitate 4.

Order: the pilot (unchanged), then `python3 bench/scale_cuda.py all --mode 2gpu`, only after a
pilot PASS and the user's OK.

## The 84 full-matrix runs, and which need more than 2 workers

Each line is one cell × 3 repetitions. "ours" = our gateway + workers; "llama-server" = the
upstream pool. "Per worker" is the load level: requests in flight per worker.

| Purpose | Case | Workers | Per worker | Systems / policies | Runs | Needs > 2 workers | 2gpu mode |
|---|---|---|---|---|---|---|---|
| Scaling (1 worker baseline) | B | 1 | 8 | ours least-loaded, llama-server | 6 | no | phase 1 (= pilot) |
| Scaling | B | 2 | 8 | ours least-loaded, llama-server | 6 | no | phase 1 (= pilot) |
| Load level | B | 1 | 4 | ours least-loaded, llama-server | 6 | no | phase 2 |
| Load level | B | 2 | 4 | ours least-loaded, llama-server | 6 | no | phase 2 |
| Routing | B | 2 | 8 | ours round-robin, prefix-only, prefix-load | 9 | no | phase 3 |
| Routing | B | 2 | 4 | ours round-robin, prefix-only, prefix-load | 9 | no | phase 3 |
| Scaling | B | 4 | 4, 8 | ours least-loaded, llama-server | 12 | **yes** | dropped |
| Routing | B | 4 | 4, 8 | ours round-robin, prefix-only, prefix-load | 18 | **yes** | dropped |
| Routing, short prefixes | A | 4 | 4, 8 | ours round-robin, prefix-load | 12 | **yes** | dropped |
| **Total** | | | | | **84** | **42 need 4 workers** | **42 kept** |

## Not tested on GPU (dropped in 2gpu mode)

- **4-worker scaling:** Case B at 4 workers, both load levels, ours and llama-server (12 runs). No
  claim about scaling beyond 2 workers.
- **Routing at 4 workers:** Case B, round-robin, prefix-only and prefix-load at 4 workers (18 runs).
  This includes the hotspot behaviour: in simulation the busiest worker gets 39–40% of requests
  under prefix-only (fair share 25%). It also includes the larger simulated hit-rate gain (+41
  points over round-robin vs +22 at 2 workers).
- **Case A** (8 groups, 141-token shared prefix, 12 runs). It is defined only at 4 workers.
  Running it at 2 workers would be a new experiment, not a kept run.

## Is routing at 2 workers a meaningful comparison?

**Yes, for a narrower question, so it is kept, last.** The rule fixed on 2026-12-22, before any
simulation, required prefix-load to be at least 10 points above round-robin in hit rate in
**every** multi-worker Case B cell, explicitly including 2 workers. The 2-worker cells passed
with +22 points (`routing_sim.py r4`: round-robin 48%, prefix-only and prefix-load 70%). The
step-level model (`hotspot_sim.py`, assumed GPU step time) predicts:

| 2 workers | Round-robin | Least-loaded | Prefix-only | Prefix-load (defaults) |
|---|---|---|---|---|
| 4 per worker: hit rate / TTFT mean / p95 (ms) | 46% / 376 / 704 | 47% / 374 / 700 | 61% / 306 / 731 | 60% / 310 / 730 |
| 8 per worker: hit rate / TTFT mean / p95 (ms) | 48% / 556 / 1208 | 48% / 489 / 948 | 58% / 474 / 1105 | 55% / 571 / 1410 |

So 2 workers can test whether prefix-aware routing raises the prefix-hit rate and lowers mean
TTFT against round-robin (about −18% predicted at 4 per worker). They cannot test what makes
routing hard at 4 or more workers: hotspots and queueing behind a popular worker. The predicted
differences at 2 workers are small, especially at 8 per worker. A 2-worker result says nothing
about 4 workers. Least-loaded is the routing baseline at 2 workers too (it runs in phases 1–2).

## Order (most important first; each phase repetition-major)

| Phase | Runs | What it answers |
|---|---|---|
| 1 scaling | 12: B, 1 vs 2 workers, 8 per worker, ours least-loaded + llama-server | Does throughput scale 1 → 2 GPUs? These are the pilot's 12 runs, **adopted** from a passed pilot on the same pod (same hostname, GPU model, calibration flags, 60 s, trace size), not rerun |
| 2 load | 12: the same at 4 per worker | Behaviour at a lighter load |
| 3 routing | 18: 2 workers, 8 then 4 per worker, ours round-robin, prefix-only, prefix-load | Routing comparison at 2 workers (see above) |

If time runs out, the remaining runs are abandoned from the end, so routing at 4 per worker is
lost first. `scale_cuda.py run --mode 2gpu --resume` continues later from `/workspace`.

## Time (2-GPU pod), from `scale_cuda.py estimate --mode 2gpu` and the 2026-12-23 pod timings

Each run takes 2 min: 50 s start and stop, 60 s of load, 10 s for in-flight requests to finish.

| Phase | Time | Elapsed |
|---|---|---|
| Connect, copy bundle, setup, model download | ~10 min | 0:10 |
| Pilot: preflight, build, validate, calibrate | ~8 min | 0:18 |
| Pilot: 12 runs (= phase 1) | 24 min | 0:42 |
| Copy results to the Mac, user's OK | ~5 min | 0:47 |
| 2gpu: preflight, incremental build, validate (calibration adopted) | ~9 min | 0:56 |
| Phase 2 load: 12 runs | 24 min | 1:20 |
| Phase 3 routing: 18 runs | 36 min | 1:56 |
| Final copy and margin | ~10 min | **≈ 2:06** |

**Hard deadline: pod start + 2 h 45 min.** At deadline − 15 min (2:30) the results are copied
and "STOP THE POD NOW" is said, whatever is still running. GPU-hours: ≈ 4.2 (2 GPUs). The pilot
finishes about 32 min after its preflight, within its 60-minute limit.

To fit 2 h: drop phase 3 at 4 per worker (9 runs, −18 min → ≈ 1:48). The run order already puts
those runs last, so stopping at 2:00 has the same effect.
