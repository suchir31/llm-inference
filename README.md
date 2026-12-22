# Distributed LLM Serving Cluster

A C++20 inference worker and a Go gateway for studying **prefix locality versus worker
load** in LLM serving. Workers run a pinned SmolLM2-135M model through a pinned
llama.cpp; the gateway routes requests across workers using prefix-cache hints and load.
A paged-KV reference decoder supports correctness experiments.

**Status:** research/portfolio prototype, **not release-ready**. The strict real-model
numerical test fails (see [Limitations](#limitations)). Current state:
[implementation status](docs/IMPLEMENTATION_STATUS.md).

## Architecture

```mermaid
flowchart LR
    Client -->|OpenAI-style chat, SSE| GW[Go gateway<br/>admission, tokenizer client,<br/>retry before first token]
    GW --> R{Router<br/>round-robin, least-loaded,<br/>prefix-only, prefix-load,<br/>ttft-aware experimental}
    M[(Membership<br/>static list or<br/>reloadable file)] -.-> R
    R --> A[C++ worker 1]
    R --> B[C++ worker 2]
    R --> C[C++ worker 3]
    subgraph W[each worker]
      S[Scheduler<br/>continuous batching,<br/>chunked prefill 32, budget 128] --> L[llama.cpp<br/>unified KV + prefix cache]
    end
    A --- W
    A -. "/healthz: load, queue age,<br/>cache hints, generation,<br/>serving_config" .-> R
    B -.-> R
    C -.-> R
```

Workers are independent processes, each with its own model copy and KV cache. The
gateway keeps no shared KV; it uses worker health summaries to choose a worker, fences
restarted workers by generation, and retries only before the first output token.
Details: [architecture](docs/ARCHITECTURE.md), [API](docs/API.md),
[failure semantics](docs/FAILURE_MODEL.md).

## One-command demo

```sh
./scripts/demo.sh           # fake backend, no download: build, 3 workers + gateway, requests, stop
./scripts/demo.sh --metal   # real SmolLM2-135M on Apple Silicon Metal (downloads ~105 MB once)
```

Requires CMake 3.20+, a C++20 compiler, Go 1.24.1+ (or a toolchain in `.tools/go`),
Python 3.9+ and Git. Tests: `./scripts/test.sh`. Manual lifecycle:
`./scripts/start-cluster.sh`, `./scripts/smoke-test.sh`, `./scripts/stop-cluster.sh`.

## Results

**Retained prompts: 4** (all results on this Mac use 4 retained prompts per worker; the `--retained` flag exists, R = 8 not accepted, cause not established: [RETAINED_PROMPTS.md](docs/RETAINED_PROMPTS.md)). **llama-server rows used `--cache-ram 0`** (its RAM prompt cache off; the pinned default is 8192 MiB), so its reuse was idle-slot only.

Apple M5 (16 GiB, fanless), Metal, SmolLM2-135M Q4_K_M. Closed loop, concurrency 4
(sequential: 1), prompts ~273 tokens with 50% shared prefix, 32 output tokens, cold
cache. Each row: **3 valid runs × 200 requests = 600 requests**, 0 failures; runs
alternate order and pass a host gate (AC power, thermal nominal, memory, background
CPU). Medians across runs; 95% run-level bootstrap CI for TTFT.
Source: `artifacts/phase2-p1-fix/summary.md`.

| System | Workers | Routing | Runs | TTFT p50 ms (95% CI) | TPOT p50 ms | Output tok/s |
|---|---|---|---|---|---|---|
| This system, sequential | 1 | — | 3 | 55.2 (55.0–55.2) | 2.48 | 234 |
| This system | 1 | — | 3 | 64.3 (63.7–65.7) | 5.19 | 524 |
| This system | 3 | round-robin | 3 | 96.9 (95.7–97.8) | 6.16 | 419 |
| This system | 3 | least-loaded | 3 | 73.4 (73.2–79.5) | 5.49 | 456 |
| This system | 3 | prefix-only | 3 | 63.1 (60.6–64.6) | 5.37 | 502 |
| This system | 3 | prefix-load | 3 | 62.9 (61.9–64.8) | 5.42 | 502 |
| Upstream `llama-server` | 1 | — | 3 | 22.5 (22.5–23.3) | 4.20 | 786 |
| Upstream `llama-server` pool | 3 | least-loaded | 3 | 30.4 (29.8–31.1) | 4.93 | 626 |

What the table shows:
- **Upstream `llama-server` is faster** than this system in every row (about 2–3×
  lower TTFT and 1.2–1.5× higher throughput).
- **Prefix-aware routing beats load-only routing** across three workers: TTFT p50 is
  35% lower than round-robin and 14% lower than least-loaded.
- **Three workers do not beat one worker here**, because all three share one GPU.
- Removing a 1 ms sleep from the worker loop (P1.5) roughly doubled single-worker
  throughput against the first measurements; see [P1.5](docs/PHASE2_P15_DIAGNOSIS.md).

Not in the table: overlap and load sweeps ([P1 report](docs/PHASE2_P1_REPORT.md)) and
the rejected chunk-128 experiment ([P3](docs/PHASE2_P3_CHUNK128.md)). Fault tests:
6/6 real-worker scenarios pass (kill before dispatch, kill mid-stream, restart with
new generation, membership remove/re-add, invalid membership file).

## Limitations

- **Upstream `llama-server` is faster** on the measured host, at every measured load.
- **One shared GPU.** All workers ran on one Apple GPU; multi-GPU and multi-host
  scaling has **not been measured** (a CUDA scaling test is prepared, not run;
  [multi-host notes](docs/MULTI_HOST.md)).
- **Outputs can vary with batching.** The same prompt can produce slightly different
  logits, and sometimes different text, depending on batch composition and cache
  history (held-out set: 2/51 Metal and 17/51 CPU trajectories changed). The adapter
  matches direct upstream llama.cpp exactly; the variation is in upstream execution.
- **The M1 strict numerical test fails:** 1-token vs 32-token prefill on CPU differs by
  0.882731 in max absolute logit (threshold 1e-3). It reproduces in upstream llama.cpp
  alone; the test is kept strict and runs in the suite. See
  [the investigation](docs/NUMERICAL_INVESTIGATION.md).
- **`ttft-aware` routing is experimental:** offline prediction error only; no live
  routing gain is claimed.
- One small model, greedy decoding, unauthenticated localhost tenancy, no TLS, no KV
  replication or transparent stream resume; the worker accepts only the SmolLM2 chat
  template. Short benchmark campaigns (3 runs per cell); p99 values are unstable.

## Repository layout

| Location | Purpose |
|---|---|
| `engine/include/cluster/` | Backend contract, scheduler, physical reference cache and decoder |
| `engine/src/` | llama.cpp adapter, worker HTTP/SSE transport |
| `engine/tests/` | Unit, numerical reproducers and held-out serving validation |
| `gateway/` | API, streaming, admission, routing, membership |
| `bench/` | Workloads, benchmark runners, host gate, analysis, soak and scaling scripts |
| `tests/` | Process integration and harness unit tests |
| `scripts/`, `deploy/` | Build, lifecycle, demo, fault injection, Compose and Prometheus |
| `docs/` | Status, reports, design notes, reproducibility |

Reproducing results: [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) and
[BENCHMARKS.md](docs/BENCHMARKS.md).
