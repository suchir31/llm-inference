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

## Phase 2 numerical controls

Keep the existing `build-real/engine_tests models/model.gguf` gate. It still
returns 1. The independent minimal reproducer also returns 1 in the original
CPU configuration and prints `max_abs: 0.882731437683`:

```sh
cmake -S engine -B build-real -DWITH_LLAMA=ON -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=OFF -DGGML_BLAS=ON -DGGML_CPU_REPACK=ON -DGGML_LLAMAFILE=ON
cmake --build build-real --target upstream_chunk_repro numerical_repro -j 4
build-real/upstream_chunk_repro models/model.gguf
```

Run each command separately: a failing numerical command intentionally returns
nonzero and must not be hidden with `|| true`. The matrix runner requires a new
output directory and refuses to overwrite prior evidence:

```sh
python3 scripts/numerical-matrix.py --output artifacts/phase2-reproduction/cpu
python3 scripts/numerical-matrix.py --ubatch 1 \
  --output artifacts/phase2-reproduction/cpu-ubatch1
cmake -S engine -B build-metal -DWITH_LLAMA=ON -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON -DGGML_BLAS=ON -DGGML_CPU_REPACK=ON -DGGML_LLAMAFILE=ON
cmake --build build-metal --target numerical_repro -j 4
python3 scripts/numerical-matrix.py --build build-metal --gpu-layers 99 \
  --output artifacts/phase2-reproduction/metal
```

Metal needs native device access. Inspect `upstream.log` for actual layer
offloading; the GPU argument alone is not proof of GPU execution. A failed
context or incomplete output is an execution error, not a numerical comparison.

Use a separate build for the CPU arithmetic controls; do not silently overwrite
the serving configuration:

```sh
cmake -S engine -B build-numerical-cpu -DWITH_LLAMA=ON -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_CPU_REPACK=OFF -DGGML_LLAMAFILE=OFF
cmake --build build-numerical-cpu --target numerical_repro -j 4
python3 scripts/numerical-matrix.py --build build-numerical-cpu --flash 0 \
  --output artifacts/phase2-reproduction/cpu-control
python3 scripts/numerical-matrix.py --build build-numerical-cpu --flash 0 --kv-f32 \
  --output artifacts/phase2-reproduction/cpu-control-kv-f32
```

Optional diagnostic F32 expansion uses the existing pinned upstream tool. This
requires approximately 514 MiB additional disk space, not a model download.
Never substitute the output for `models/model.gguf` or its serving fingerprint:

```sh
cmake -S third_party/llama.cpp -B build-baseline -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF
cmake --build build-baseline --target llama-quantize -j 4
build-baseline/bin/llama-quantize --allow-requantize \
  models/model.gguf models/model-dequant-f32.gguf F32 4
python3 scripts/numerical-matrix.py --build build-numerical-cpu --flash 0 \
  --model models/model-dequant-f32.gguf \
  --output artifacts/phase2-reproduction/dequant-f32
python3 scripts/numerical-matrix.py --build build-numerical-cpu --flash 0 --kv-f32 \
  --model models/model-dequant-f32.gguf \
  --output artifacts/phase2-reproduction/dequant-f32-kv-f32
python3 -m unittest discover -s tests/unit -v
```

The last numerical configuration passed the recorded 168 comparisons; this is
a diagnostic result, not M1 acceptance. Full findings and limits are in
[the P0 report](PHASE2_P0_REPORT.md). Every matrix archives source snapshots,
hashes, build cache, explicit fixture token IDs, requested/actual context sizes,
full metrics and upstream logs. The runner has a ten-minute per-process timeout;
it returns 2 for incomplete or inconsistent evidence. CPU and Metal results are
within-backend comparisons against each backend's own chunk-32 reference, not a
CPU-to-Metal full-logit comparison.

## P0.2 controls

P0.2 uses the same pinned dependencies. Build the current worker as well as the
diagnostic targets; do not reuse an older worker binary after rebuilding libraries.
The CPU/control build flags and F32 expansion are specified above.

```sh
cmake -S engine -B build-real
cmake --build build-real --target replay_repro serving_validation worker -j 4
cmake -S engine -B build-metal
cmake --build build-metal --target replay_repro serving_validation worker -j 4
cmake -S engine -B build-numerical-cpu
cmake --build build-numerical-cpu --target replay_repro serving_validation -j 4
```

The minimal replay uses only upstream code and one comparison. Its expected
exit is 1, with max absolute error `0.5712199211120605`:

```sh
build-real/replay_repro models/model.gguf 0 -1 0 - 189
```

For the full 17-case replay matrix, arguments are model, GPU layers, flash
(-1 auto / 0 off / 1 on), F32-KV flag, and optional trace prefix. Give the recorder
a new output directory for each run; nonzero numerical results are intentional.

```sh
python3 scripts/record-numerical.py --output artifacts/p02-repeat/replay-cpu -- \
  build-real/replay_repro models/model.gguf 0 -1 0
python3 scripts/record-numerical.py --output artifacts/p02-repeat/replay-no-flash -- \
  build-real/replay_repro models/model.gguf 0 0 0
python3 scripts/record-numerical.py --output artifacts/p02-repeat/replay-kv-f32 -- \
  build-real/replay_repro models/model.gguf 0 -1 1
python3 scripts/record-numerical.py --output artifacts/p02-repeat/replay-metal -- \
  build-metal/replay_repro models/model.gguf 99 -1 0
python3 scripts/record-numerical.py --output artifacts/p02-repeat/trace-cpu -- \
  build-real/replay_repro models/model.gguf 0 -1 0 artifacts/p02-repeat/trace-cpu/tensor
python3 scripts/record-numerical.py --output artifacts/p02-repeat/trace-f32 -- \
  build-numerical-cpu/replay_repro models/model-dequant-f32.gguf 0 0 1 artifacts/p02-repeat/trace-f32/tensor
python3 scripts/analyze-replay-trace.py \
  artifacts/p02-repeat/trace-cpu/tensor-cold.jsonl \
  artifacts/p02-repeat/trace-cpu/tensor-replay.jsonl \
  artifacts/p02-repeat/trace-cpu/aligned-tensors.json
python3 scripts/check-replay-kv.py artifacts/p02-repeat/trace-cpu
```

The trace callback captures named F32/F16 intermediates up to 500,000 elements.
Different KV layouts are not compared by flattening. The logical-KV script's
mapping is specific to the original 189-token case; it must not be applied to
another case. Compare tensor names **and operation and occurrence**. The graph's
unused mixed-input embedding branch is not the active token-input path.

Held-out validation uses a frozen seven-fixture file. The last `1` enables the
upstream-only F32-weight/F32-KV diagnostic path; Q4 runs compare the actual adapter
to equivalent direct upstream operation histories:

```sh
python3 scripts/record-numerical.py --output artifacts/p02-repeat/heldout-cpu -- \
  build-real/serving_validation models/model.gguf tests/fixtures/p02-heldout.json 0
python3 scripts/record-numerical.py --output artifacts/p02-repeat/heldout-metal -- \
  build-metal/serving_validation models/model.gguf tests/fixtures/p02-heldout.json 99
python3 scripts/record-numerical.py --output artifacts/p02-repeat/heldout-f32 -- \
  build-numerical-cpu/serving_validation models/model-dequant-f32.gguf tests/fixtures/p02-heldout.json 0 1
```

Recorded Q4 runs exit 1 because strict serving comparisons fail, while their
adapter-fidelity comparisons pass exactly. F32 exits 0. Do not interpret exit 1
as an adapter mismatch without inspecting the separate summary fields. Default
recorder timeout is 1,200 seconds; runtime failures/incomplete output return 2.

Real HTTP/SSE smoke uses isolated ports 19180/19181 and always stops its own
processes. It requires localhost access; Metal also requires native GPU access.
Both builds need their Go gateway binary from `scripts/build.sh`.

```sh
python3 scripts/record-numerical.py --output artifacts/p02-repeat/http-cpu -- \
  python3 scripts/real-serving-smoke.py build-real 0
python3 scripts/record-numerical.py --output artifacts/p02-repeat/http-metal -- \
  python3 scripts/real-serving-smoke.py build-metal 99
./scripts/test.sh
build-real/engine_tests models/model.gguf
```

Historical `scripts/test.sh` writes `bench/results/integration-logs`; save that
directory before running and restore it after archiving fresh logs. P0.2 did so.
All fresh raw results are under `artifacts/phase2-p02/`, separate from P0 evidence.
No P1 performance experiment is included in these commands.
