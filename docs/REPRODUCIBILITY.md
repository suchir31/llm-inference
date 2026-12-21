# Reproducibility

Requirements: CMake 3.20+, C++20 compiler, Python 3.9+, Go 1.24.1+, Git and Internet access for initial dependencies. Tested locally with Apple Clang 21.0.0, CMake 4.5.1, Python 3.9.6, Go 1.24.1. Python production/test scripts use only the standard library. PDF readers and clang-format installed during development are not runtime dependencies.

`dependencies.json` pins the llama commit, header dependencies and model revision/checksum. `scripts/fetch-deps.py` verifies hashes, preserves an existing incompatible llama checkout and keeps weights out of version control. Model: [SmolLM2-135M-Instruct GGUF](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF), Apache-2.0, Q4_K_M, SHA-256 `2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d`. The worker pool's fingerprint must change whenever model/tokenizer/template or position semantics change.

```sh
./scripts/build.sh
./scripts/test.sh
python3 -m unittest discover -s tests/unit -v
REAL=ON BUILD=build-real ./scripts/build.sh
build-real/engine_tests models/model.gguf # currently fails the strict numerical gate; see NUMERICAL_INVESTIGATION.md
./scripts/start-cluster.sh --build build-real --backend llama --workers 3
./scripts/smoke-test.sh
./scripts/stop-cluster.sh
```

Native Metal (not inside Docker Desktop):

```sh
REAL=ON METAL=ON BUILD=build-metal ./scripts/build.sh
./scripts/start-cluster.sh --build build-metal --backend llama --gpu-layers 99 --workers 3
```

Docker Compose is a fake-backend CPU demonstration: `docker compose -f deploy/compose.yaml up --build`. It is provided but was not executed here because Docker is not installed. It publishes only gateway and Prometheus on loopback; worker ports remain internal. Container base tags are versioned but not digest-pinned; deployment is not bit-for-bit reproducible until digests are frozen.

The launcher writes process identities (PID plus start time) and exact argv in `.run/cluster.json`. Stop/kill refuses to act on a reused PID. Logs contain lifecycle events, not prompts. A stale file after a crash can be cleared with the stop script. Do not run two launchers on the same state directory or ports.

Benchmark reproducibility:

```sh
./scripts/run-benchmarks.sh --backend fake --suite routing --repeats 3
./scripts/run-benchmarks.sh --backend llama --build build-real --suite engine --repeats 3
./scripts/run-benchmarks.sh --backend llama --build build-real --suite routing --repeats 3
./scripts/run-benchmarks.sh --backend fake --suite workloads --repeats 2
python3 bench/failure.py
python3 bench/analyze.py bench/results
```

Each run writes config, source hash, Git commit if available, toolchains, hardware, power state, dependency lock, cluster argv, raw request measurements, aggregate statistics and sampled summed process RSS. A null Git commit means this originally empty directory had no Git repository; no commit hash is fabricated. Three workers share one host and memory bandwidth. RSS sums can double-count shared pages and are not physical-device peak memory. Thermal state is currently not instrumented. Small p99 estimates are explicitly labeled unstable.

Sanitizers:

```sh
cmake -S engine -B build-asan -DSANITIZE=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build-asan -j 4
ctest --test-dir build-asan --output-on-failure
cmake -S engine -B build-tsan -DTSAN=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build-tsan -j 4
ctest --test-dir build-tsan --output-on-failure
(cd gateway && go test -race -timeout 60s ./...)
```
