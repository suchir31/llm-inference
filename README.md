# Distributed LLM Serving Cluster

A C++20 inference worker and Go gateway for studying **prefix locality versus worker load**. Runs a pinned SmolLM2 135M model through llama.cpp, with an independently owned paged-KV reference decoder for correctness experiments.

This is a working research/portfolio implementation with an **unresolved real-model numerical release blocker**: the strict long-prompt chunk-equivalence test fails. See [the investigation](docs/NUMERICAL_INVESTIGATION.md). It is not a production availability claim. See [implementation status](docs/IMPLEMENTATION_STATUS.md) for completed features and remaining release gates, and [measured results](docs/BENCHMARKS.md) for both gains and regressions.

```mermaid
flowchart LR
    Client -->|OpenAI-style chat / SSE| Gateway[Go gateway]
    Gateway --> Router[Prefix + load router]
    Router --> A[C++ worker A]
    Router --> B[C++ worker B]
    Router --> C[C++ worker C]
    A --> Backends[llama.cpp / fake / reference]
    A -. health + cache hints .-> Router
    B -. health + cache hints .-> Router
    C -. health + cache hints .-> Router
```

Requires CMake 3.20+, a C++20 compiler, Go 1.24.1+, Python 3.9+, and Git. Initial dependency/model downloads require Internet access. Scripts also recognize a Go toolchain under `.tools/go`.

```sh
# Fast, deterministic local demo (no model download)
./scripts/build.sh
./scripts/start-cluster.sh --workers 3
./scripts/smoke-test.sh
./scripts/test.sh
./scripts/stop-cluster.sh

# Real CPU inference; downloads and verifies the 105 MB GGUF
REAL=ON BUILD=build-real ./scripts/build.sh
build-real/engine_tests models/model.gguf
./scripts/start-cluster.sh --build build-real --backend llama --workers 3
./scripts/smoke-test.sh
./scripts/stop-cluster.sh
```

On Apple Silicon, native Metal is available through `REAL=ON METAL=ON BUILD=build-metal ./scripts/build.sh`, then `--build build-metal --backend llama --gpu-layers 99`. Metal workers run natively; the Compose example uses the fake CPU backend.

Streaming demo:

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"cluster-model","messages":[{"role":"user","content":"Explain prefix caching briefly."}],"max_tokens":64,"stream":true}'
curl -s http://127.0.0.1:8080/metrics
```

Implemented:

- Continuous batching, chunked prefill, conservative token reservations, bounded queues, cancellation and deadlines.
- Physical reference KV blocks, immutable sharing, collision-safe prefix lookup, LRU eviction and causal attention checks. llama.cpp keeps ownership of its real KV memory.
- Four routing policies, shared tokenization, expiring hints, restart generations, admission limits and Prometheus metrics.
- Streaming/non-streaming chat, usage accounting, one pre-output retry, explicit stream interruption and graceful drain.
- Unit, numerical, race, sanitizer, process integration and fault-injection tests; seeded benchmark workloads and raw result manifests.

```sh
./scripts/run-benchmarks.sh --backend llama --build build-real --suite engine --repeats 3
./scripts/run-benchmarks.sh --backend llama --build build-real --suite routing --repeats 3
python3 bench/failure.py
python3 bench/analyze.py bench/results
```

The fault demo starts its own three-worker cluster, kills the worker serving a stream, verifies interruption, waits for measured health removal, starts a replacement and verifies successful new requests. Stop an existing launcher-managed cluster before running it.

| Location | Purpose |
|---|---|
| `engine/include/cluster/` | Backend contract, scheduler, owned physical cache/reference decoder |
| `engine/src/` | llama.cpp adapter and worker HTTP/SSE transport |
| `gateway/internal/` | API, streaming, admission, routing and health membership |
| `bench/` | Seeded workloads, open/closed-loop client, analysis and raw evidence |
| `tests/` | Process integration and benchmark accounting tests |
| `scripts/`, `deploy/` | Build, local lifecycle, fault injection, Compose and Prometheus |

Read [architecture](docs/ARCHITECTURE.md), [API](docs/API.md), [failure semantics](docs/FAILURE_MODEL.md), [reproducibility](docs/REPRODUCIBILITY.md), and [benchmark methodology/results](docs/BENCHMARKS.md).

Current limits include one small pinned model, greedy generation, static discovery, unauthenticated localhost tenancy, one physical host, heuristic routing calibration, and short benchmark/soak durations. No custom real-model paged-attention kernel, KV replication, or transparent stream continuation is claimed.
