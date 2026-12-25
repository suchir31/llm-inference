# Distributed LLM Serving Cluster

A C++20 inference worker and a Go gateway for studying **prefix locality versus worker load**
in LLM serving. Workers run a pinned SmolLM2 model through a pinned llama.cpp; the gateway
routes requests across workers using prefix-cache hints and load.

**Status: research prototype, not release-ready.**

- **Upstream `llama-server` is faster than this system on the Mac** in every matched comparison.
- **The strict M1 numerical test FAILS.** It is accepted as a known limit and stays strict in the suite.
- **GPU, 2x A40: the pilot PASSED** and the 1-to-2-GPU matrix ran (42/42 runs). llama-server
  still wins on latency, and routing on 2 GPUs showed little or no clear gain. **4 GPUs were not
  tested.** The earlier 2x RTX 4090 pilot stays recorded as FAIL (client CPU 76.9%; limit 70%).
- **Not done yet:** a clean-checkout rebuild and reproduction, and an external review.

All numbers below come from the [P7 final report](docs/P7_FINAL_REPORT.md) and
[GPU results](docs/GPU_RESULTS.md), which name the committed source file for each one. Current
state: [implementation status](docs/IMPLEMENTATION_STATUS.md).

### GPU at a glance: 2x NVIDIA A40 (2026-12-25)

SmolLM2-1.7B Q4_K_M, about 1,110-token prompts with a shared ~1,000-token prefix, 16 output
tokens, closed loop, 60 s of load, 3 repeats. Median (min–max) over the repeats; one worker or
one llama-server per GPU, least-loaded.

| GPUs | Requests per GPU | System | Output tok/s | TTFT mean ms | TTFT p95 ms |
|---|---|---|---|---|---|
| 1 | 8 | this system | 66.6 (65.9–69.3) | 867 (825–874) | 1345 (1317–1352) |
| 1 | 8 | llama-server | 70.3 (61.6–71.3) | **530** (511–611) | 1312 (1224–1474) |
| 2 | 8 | this system | 134.2 (129.3–136.7) | 862 (843–898) | 1375 (1372–1398) |
| 2 | 8 | llama-server | 128.6 (120.3–134.3) | **559** (509–606) | 1443 (1340–1468) |
| 1 | 4 | this system | 64.5 (62.6–64.9) | 420 (414–435) | 648 (647–658) |
| 1 | 4 | llama-server | **73.8** (72.1–74.9) | **341** (339–351) | **618** (594–625) |
| 2 | 4 | this system | 127.5 (125.6–129.3) | 427 (423–437) | 781 (712–815) |
| 2 | 4 | llama-server | **137.5** (134.2–139.5) | **361** (360–372) | **658** (611–666) |

Bold: llama-server better, outside the repeat range. Scaling 1 → 2 GPUs: this system 2.02x and
1.98x, llama-server 1.83x and 1.86x. One request of 31,258 failed (HTTP 429, cause unknown). The
pod had no separate `/workspace` volume. Routing table and limits: [GPU results](docs/GPU_RESULTS.md).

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

Workers are independent processes, each with its own model copy and KV cache. The gateway keeps
no shared KV. It uses worker health summaries to choose a worker, fences restarted workers by
generation, and retries only before the first output token. Admission: `-max-active` (default
workers x slots), `-max-queue`, `-tenant-limit`. Details: [architecture](docs/ARCHITECTURE.md),
[API](docs/API.md), [failure semantics](docs/FAILURE_MODEL.md).

## Build and run

Requires CMake 3.20+, a C++20 compiler, Go 1.24.1+ (or a toolchain in `.tools/go`), Python 3.9+
and Git. `scripts/fetch-deps.py`, called by the build, downloads the pinned llama.cpp source, two
header libraries and (for real-model builds) the model into `third_party/` and `models/`. None of
them are committed.

```sh
./scripts/demo.sh            # fake backend, no download: build, 3 workers + gateway, requests, stop
./scripts/demo.sh --metal    # real SmolLM2-135M on Apple Silicon Metal (downloads the model once)

./scripts/build.sh           # fake/reference backend: build, C++ tests, gateway
./scripts/test.sh            # C++, Go (race detector), process integration and Python unit tests
./scripts/start-cluster.sh && ./scripts/smoke-test.sh && ./scripts/stop-cluster.sh

# Real model on Metal
REAL=ON METAL=ON BUILD=build-metal ./scripts/build.sh
./scripts/start-cluster.sh --build build-metal --backend llama --gpu-layers 99 --workers 3
```

The real-model test suite contains the strict M1 test, so its test step is **expected to fail**
on that one test ([reproducibility](docs/REPRODUCIBILITY.md)). CUDA host:
`scripts/make_gpu_bundle.sh` here, then `scripts/setup_cuda_host.sh` on the host
([GPU runbook](docs/GPU_RUNBOOK.md)).

## Results

### Mac: Apple M5, 16 GiB, Metal, SmolLM2-135M Q4_K_M

Closed loop, concurrency 4 (sequential: 1), 50% shared prefix, cold cache, 4 retained prompts.
3 valid runs x 200 requests per row, 0 failed requests. Medians, run-level bootstrap 95% CI.
llama-server ran with `--cache-ram 0`.

| System | Workers | Routing | TTFT p50 ms (95% CI) | TPOT p50 ms | Output tok/s |
|---|---|---|---|---|---|
| This system, sequential | 1 | — | 55.2 (55.0–55.2) | 2.48 | 234.3 |
| This system | 1 | — | 64.3 (63.7–65.7) | 5.19 | 524.2 |
| This system | 3 | round-robin | 96.9 (95.7–97.8) | 6.16 | 419.4 |
| This system | 3 | least-loaded | 73.4 (73.2–79.5) | 5.49 | 456.4 |
| This system | 3 | prefix-only | 63.1 (60.6–64.6) | 5.37 | 502.0 |
| This system | 3 | prefix-load | 62.9 (61.9–64.8) | 5.42 | 502.3 |
| **llama-server** | 1 | — | **22.5 (22.5–23.3)** | **4.20** | **785.9** |
| **llama-server pool** | 3 | least-loaded | **30.4 (29.8–31.1)** | **4.93** | **626.1** |

- **llama-server is faster in every matched row.** One server against one worker: TTFT p50 22.5
  vs 64.3 ms, 785.9 vs 524.2 tok/s. It also leads at every closed-loop load level from concurrency
  1 to 32 in the earlier load sweep ([P1 report](docs/PHASE2_P1_REPORT.md)).
- Inside this system, prefix-aware routing lowers TTFT p50 by 35% against round-robin (62.9 vs
  96.9 ms) and by 14% against least-loaded (62.9 vs 73.4 ms). This is not a comparison with
  llama-server.
- Three workers do not beat one here, because all three share one GPU.

### Correctness

| Check | Result |
|---|---|
| Adapter vs direct upstream llama.cpp logits (held-out) | 3,915/3,915 equal on CPU and on Metal |
| **M1 strict test** (1-token vs 32-token prefill, limit 1e-3) | **FAIL**: max abs 0.882731 (CPU); 0.032097 with full Metal offload |
| CUDA correctness gate (one RTX 4090; one A40) | 0 of 2,961 adapter-vs-direct failures on each |

### GPU (CUDA)

- **2x A40 (2026-12-25): pilot PASS** (every check; client CPU max 2.3% of a core per process),
  then the 2gpu matrix, 42/42 runs ok (table above). Routing at 2 GPUs: no clear gain at 8 requests
  per GPU; at 4 per GPU prefix-aware routing raised the prefix-hit rate by 5 to 6 points and lowered
  TTFT mean by 6 to 7% against round-robin, but its TTFT p95 was worse than least-loaded's at both
  loads. **4 GPUs were not tested.** Details: [GPU results](docs/GPU_RESULTS.md).
- **2x RTX 4090 (2026-12-23): pilot FAIL.** Client CPU reached 76.9% of one core, against a limit
  of 70%, so its single scaling measurement (1.88x) is not a passing result. Its raw runs are in
  Appendix A of the [P7 report](docs/P7_FINAL_REPORT.md), with the reasons they must not be quoted.

### Reliability

- Real-worker fault tests: 6/6 pass (kill before dispatch, kill mid-stream, restart with a new
  generation, membership remove and re-add, invalid membership file).
- Overnight soak: **PASS.** 7 hours, 3 Metal workers, 64,200 requests in 214 windows, 0 failures;
  memory growth below 0 for every process (limit 10%); TTFT p50 drift at most +5.5% (limit 25%).
  **Caveat:** the 16 GiB host was under memory pressure ("warning" in 191 of 214 windows, swap
  peak 17,358 MiB, mostly other applications), so this is reliability evidence, not a controlled
  performance result.

## Known limits

- **llama-server is faster on the Mac.**
- **M1 strict numerical test: FAIL**, accepted as a known limit for this release. It reproduces in
  upstream llama.cpp alone: llama.cpp selects different kernels by batch size. Forcing the 1-token
  kernels removes the difference but makes 128-token Metal prefill 7.6x slower and still leaves
  36/51 held-out strict comparisons failing, so it is not used
  ([investigation](docs/NUMERICAL_INVESTIGATION.md); raw evidence at tags `m1-diag-kernel-paths`
  and `m1-diag-metal-paths`).
- **GPU:** measured on 1 and 2 A40s only; **4 GPUs not tested**. llama-server wins on latency
  there too; routing on 2 GPUs showed little or no clear gain. The RTX 4090 pilot stays FAIL.
- **Not done:** clean-checkout rebuild and reproduction; external review.
- **Not tested:** Docker execution, network partitions, repeated failure sweeps, multi-host.
- Outputs can vary with batching and cache history (held-out: 17/51 CPU and 2/51 Metal
  trajectories changed).
- `ttft-aware` routing is experimental: offline estimator error only, no live routing result.
- Retained prompts fixed at 4 (8 not accepted, cause not established).
- Single host; no TLS or authenticated tenancy; no KV replication or stream resume. 3 runs per
  cell; p99 values are unstable.

## Third-party software and models

Nothing below is committed to this repository. `scripts/fetch-deps.py` downloads each item at the
pinned version recorded in [dependencies.json](dependencies.json) (the CUDA model is pinned in
`bench/scale_cuda.py`).

| Component | Use | License |
|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp), commit `e1c548b6` | inference backend; `llama-server` baseline | MIT |
| [cpp-httplib](https://github.com/yhirose/cpp-httplib) 0.18.3 | worker HTTP server | MIT |
| [nlohmann/json](https://github.com/nlohmann/json) 3.11.3 | JSON in the worker | MIT |
| [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), Q4_K_M GGUF by [bartowski](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) | Mac model | Apache-2.0 |
| [SmolLM2-1.7B-Instruct GGUF](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF), Q4_K_M | CUDA model | Apache-2.0 |

## License

No license has been chosen for this repository yet, so all rights are reserved. The third-party
components above keep their own licenses.

## Repository layout

| Location | Purpose |
|---|---|
| `engine/` | C++ backend contract, scheduler, reference cache and decoder, llama.cpp adapter, worker HTTP/SSE, tests |
| `gateway/` | Go API, streaming, admission, routing, membership |
| `bench/` | Workloads, benchmark runners, host gate, soak, routing simulations, GPU scaling |
| `tests/` | Process integration and harness unit tests |
| `scripts/`, `deploy/` | Build, lifecycle, demo, GPU bundle and setup, fault injection, Compose and Prometheus |
| `docs/` | Status, reports (including P7), design notes, reproducibility, GPU runbooks |
| `artifacts/` | Committed raw evidence cited by the reports |
