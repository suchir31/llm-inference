# Distributed LLM Serving Cluster

<!-- DRAFT (2026-12-22) of the final README. Replace README.md with this once the GPU run is
done. Every «GPU: ...» placeholder must be filled from artifacts/scale-cuda*/ or the whole
section removed; nothing here may be filled by hand-estimating. -->

A C++20 inference worker and a Go gateway for studying **prefix locality versus worker
load** in LLM serving. Workers run a pinned SmolLM2 model through a pinned llama.cpp; the
gateway routes requests across workers using prefix-cache hints and load.

**Status:** research/portfolio prototype, **not release-ready**. The strict real-model
numerical test fails (see [Limitations](#limitations)). Current state:
[implementation status](docs/IMPLEMENTATION_STATUS.md).

## Architecture

```mermaid
flowchart LR
    Client -->|OpenAI-style chat, SSE| GW[Go gateway<br/>admission limits, tokenizer client,<br/>retry before first token]
    GW --> R{Router<br/>round-robin, least-loaded,<br/>prefix-only, prefix-load,<br/>ttft-aware experimental}
    M[(Membership<br/>static list or<br/>reloadable file)] -.-> R
    R --> A[C++ worker 1]
    R --> B[C++ worker 2]
    R --> C[C++ worker N]
    subgraph W[each worker]
      S[Scheduler<br/>continuous batching,<br/>chunked prefill 32, budget 128] --> L[llama.cpp<br/>unified KV, 4 retained prompts]
    end
    A --- W
    A -. "/healthz every 1 s: load, queue age,<br/>cache hints, generation,<br/>serving_config" .-> R
    B -.-> R
    C -.-> R
```

Workers are independent processes, each with its own model copy and KV cache. The gateway
keeps no shared KV; it uses worker health summaries to choose a worker, fences restarted
workers by generation, and retries only before the first output token. Admission:
`-max-active` (default workers x slots), `-max-queue`, `-tenant-limit`. Cache reuse is
per tenant. Details: [architecture](docs/ARCHITECTURE.md), [API](docs/API.md),
[failure semantics](docs/FAILURE_MODEL.md).

## One-command demo

```sh
./scripts/demo.sh           # fake backend, no download: build, 3 workers + gateway, requests, stop
./scripts/demo.sh --metal   # real SmolLM2-135M on Apple Silicon Metal (downloads ~105 MB once)
```

GPU host (Linux, CUDA): `scripts/make_gpu_bundle.sh` here, then on the host
`scripts/setup_cuda_host.sh pilot`; see [GPU runbook](docs/GPU_RUNBOOK.md).

## Results

### Multi-GPU routing (CUDA)

«GPU: host, e.g. AWS g6.12xlarge, 4x NVIDIA L4 24 GB, driver/CUDA versions, date»
SmolLM2-1.7B-Instruct Q4_K_M; ours 32/128, 4 retained prompts; llama-server at its default
8,192 MiB RAM prompt cache. Closed loop, 300 requests per run, 3 runs per cell, medians.
Routing calibrated once on one worker before the matrix: `-prefill-rate` «GPU: value»
tokens/ms, `-load-penalty` «GPU: value» ms. Correctness gate on CUDA: «GPU: 0 / N» adapter-vs-direct
failures. Source: `artifacts/scale-cuda/summary.md`.

**Case B** (24 groups, ~1,000-token shared prefix, ~1,100-token prompts; 4 workers x 4
retained = 16 prompts < 24 groups). Primary: TTFT mean and p95; secondary: TTFT p50, tok/s,
hit rate. All rows, losses included.

| Workers | Req/worker | System | Policy | TTFT mean | TTFT p95 | TTFT p50 | tok/s | Hit rate |
|---|---|---|---|---|---|---|---|---|
| 1 | 4 / 8 | ours | least-loaded | «GPU» | «GPU» | «GPU» | «GPU» | «GPU» |
| 1 | 4 / 8 | llama-server | — | «GPU» | «GPU» | «GPU» | «GPU» | «GPU» |
| 2, 4 | 4 / 8 | ours | round-robin, least-loaded, prefix-only, prefix-load | «GPU» | «GPU» | «GPU» | «GPU» | «GPU» |
| 2, 4 | 4 / 8 | llama-server pool | least-loaded | «GPU» | «GPU» | «GPU» | «GPU» | «GPU» |

**Case A** (8 groups, 141-token prefix; control case: every prefix fits), 4 workers:
round-robin vs prefix-load: «GPU: table».

Scaling, ours (tok/s at N workers / N x 1 worker): 2 workers «GPU», 4 workers «GPU»;
llama-server «GPU», «GPU». Pilot: «GPU: PASS/FAIL, scaling 2 vs 1 = x, client/gateway CPU %».

What the GPU results show: «GPU: 3-5 bullets written only from the table, including where
prefix-aware routing loses (the simulation predicts worse p95 than least-loaded at 8 per
worker) and how llama-server's RAM prompt cache compares».

Expectation before the run (simulation only, [routing plan](docs/ROUTING_WORKLOAD_PLAN.md)):
prefix-aware routing raises Case B hit rate from ~48% to ~80% at 4 workers and roughly halves
mean TTFT at 4 per worker, but concentrates load (busiest worker 39-40% of requests) and can lose
on p95 at 8 per worker; llama-server's RAM cache should reach ~100% hits.

### Single Apple GPU (Metal)

**4 retained prompts per worker. llama-server rows used `--cache-ram 0`** (RAM prompt cache
off; idle-slot reuse only), so they understate llama-server when prompts recur under load.

Apple M5 (16 GiB, fanless), Metal, SmolLM2-135M Q4_K_M. Closed loop, concurrency 4
(sequential: 1), prompts ~273 tokens with 50% shared prefix, 32 output tokens, cold cache.
Each row: 3 valid runs x 200 requests, 0 failures, host gate passed. Medians; 95% run-level
bootstrap CI for TTFT. Source: `artifacts/phase2-p1-fix/summary.md`.

| System | Workers | Routing | TTFT p50 ms (95% CI) | TPOT p50 ms | Output tok/s |
|---|---|---|---|---|---|
| This system, sequential | 1 | — | 55.2 (55.0–55.2) | 2.48 | 234 |
| This system | 1 | — | 64.3 (63.7–65.7) | 5.19 | 524 |
| This system | 3 | round-robin | 96.9 (95.7–97.8) | 6.16 | 419 |
| This system | 3 | least-loaded | 73.4 (73.2–79.5) | 5.49 | 456 |
| This system | 3 | prefix-only | 63.1 (60.6–64.6) | 5.37 | 502 |
| This system | 3 | prefix-load | 62.9 (61.9–64.8) | 5.42 | 502 |
| Upstream `llama-server` | 1 | — | 22.5 (22.5–23.3) | 4.20 | 786 |
| Upstream `llama-server` pool | 3 | least-loaded | 30.4 (29.8–31.1) | 4.93 | 626 |

- **Upstream `llama-server` is faster** on this host in every row.
- **Prefix-aware routing beats load-only routing** across three workers sharing one GPU
  (TTFT p50 35% below round-robin, 14% below least-loaded).
- Three workers do not beat one here, because all three share one GPU.

### Reliability

- Gateway/client capacity (fake workers): 4 workers at 500 tok/s each reach 91.3% of ideal
  (median of 3; 91.4/91.2/91.3%), client and gateway under 25% CPU.
- Fault tests: 6/6 real-worker scenarios pass (kill before dispatch, kill mid-stream, restart
  with new generation, membership remove/re-add, invalid membership file).
- Overnight soak on the merged build: **PASS**. 7 hours (23:01:59 to 06:02:29), 3 Metal workers,
  64,200 requests in 214 windows, 0 failures; memory growth below 0 for workers and gateway
  (limit 10%); TTFT p50 drift at most +5.5% (limit 25%). Caveat: the 16 GB host was under memory
  pressure ("warning" in 191 of 214 windows, swap peak 17.4 GB, mostly other applications).
  Network partitions, repeated failure sweeps and multi-host were not run.

## Limitations

- **Upstream `llama-server` is faster on the Apple host.** «GPU: state the CUDA comparison
  honestly, including hit-rate differences from llama-server's RAM prompt cache.»
- **Outputs can vary with batching.** The same prompt can produce slightly different logits,
  and sometimes different text, depending on batch composition and cache history (held-out
  set: 2/51 Metal and 17/51 CPU trajectories changed). The adapter matches direct upstream
  llama.cpp exactly; the variation is in upstream execution.
- **The M1 strict numerical test fails, and this release accepts it as a known limit.**
  1-token vs 32-token prefill differs by 0.882731 in max absolute logit on CPU and by 0.032097
  with full Metal offload (threshold 1e-3, unchanged; the test stays strict and runs in the
  suite). It reproduces in upstream llama.cpp alone. The cause is that llama.cpp picks
  different kernels for different batch sizes: on CPU the i8mm quantized matmul and tiled
  flash attention (64+ tokens), on Metal the few-row and tensor-API matmuls and a
  flash-attention switch at 20 tokens. Forcing the 1-token kernels everywhere removes the
  difference in diagnostic builds but makes Metal prefill 7.6x slower and still leaves 36/51
  held-out comparisons failing, so it is not used. One fixture, model and machine. See
  [the investigation](docs/NUMERICAL_INVESTIGATION.md).
- **Retained prompts stay at 4:** 8 was not accepted (margin change above the Metal limit in 3
  scenarios; cause not established).
- **Prefix-aware routing concentrates load** on workers holding popular prefixes; the router's
  costs are linear and its view of worker state is up to 1 s old.
- **`ttft-aware` routing is experimental:** offline prediction error only; no live gain claimed.
- Multi-host not measured ([notes](docs/MULTI_HOST.md)). Greedy decoding, unauthenticated
  localhost tenancy, no TLS, no KV replication or stream resume; SmolLM2 chat template only.
  3 runs per cell; p99 values are unstable.

## Repository layout

| Location | Purpose |
|---|---|
| `engine/include/cluster/` | Backend contract, scheduler, physical reference cache and decoder |
| `engine/src/` | llama.cpp adapter, worker HTTP/SSE transport |
| `engine/tests/` | Unit, numerical reproducers and held-out serving validation |
| `gateway/` | API, streaming, admission, routing, membership |
| `bench/` | Workloads, benchmark runners, host gate, soak, routing simulations, GPU scaling |
| `tests/` | Process integration and harness unit tests |
| `scripts/`, `deploy/` | Build, lifecycle, demo, GPU bundle/setup, fault injection, Compose and Prometheus |
| `docs/` | Status, reports, design notes, reproducibility, GPU runbook |

Reproducing results: [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md),
[BENCHMARKS.md](docs/BENCHMARKS.md), [GPU runbook](docs/GPU_RUNBOOK.md).
