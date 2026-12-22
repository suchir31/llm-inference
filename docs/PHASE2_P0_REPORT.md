# Phase 2 P0: upstream numerical isolation

**Disposition: BLOCKED. M1 numerical acceptance is not passed.** The original
Q4 CPU test still fails `max_abs < 1e-3`; no tolerance, serving dependency, model,
or runtime configuration was changed. P1 performance baselines and P2/P3
optimizations stop at this gate as required by the Phase 2 brief.

## Root problem and findings

The 132-token fixture differs by **0.882731437683** between one-token and
32-token prefill in a standalone program linked only to pinned llama.cpp.
It uses fresh contexts, explicit positions and sequence ID 0, and copies the
final prompt's full vocabulary logits before freeing each context. The result
exactly matches the original adapter test. Project scheduling, routing and
prefix-cache code are therefore not necessary to reproduce this failure.

The broader matrix shows upstream sensitivity to execution shape and precision:

| Configuration | Failures / comparisons | Worst max absolute error | Original fixture, chunk 1 vs 32 |
|---|---:|---:|---:|
| Original CPU, Q4, F16 KV, flash auto | 150 / 168 | 1.379105926 | 0.882731438 |
| Native Metal, Q4, F16 KV, flash auto | 143 / 168 | 0.048521042 | 0.032096863 |
| Original CPU, physical microbatch 1 | 7 / 168 | 0.571219921 | 0 |
| CPU controls, Q4, F16 KV | 84 / 168 | 0.976429939 | See raw matrix |
| CPU controls, Q4, F32 KV | 91 / 168 | 0.955230713 | See raw matrix |
| CPU controls, dequantized F32 weights, F16 KV | 87 / 168 | 0.009366035 | 0 |
| CPU controls, dequantized F32 weights, F32 KV | **0 / 168** | **0.000027657** | See raw matrix |

“CPU controls” means BLAS, CPU repacking and llamafile disabled at build time,
and flash attention disabled at context creation. This is still an optimized
native CPU build, not a scalar or exact-arithmetic reference. Each matrix uses
four threads, logical batch 128, physical microbatch 128 unless noted, unified
KV, 12 sequence IDs and context capacity 6,144.

The F32 model is a local **expansion of the pinned quantized weights**, not a
download of the original high-precision checkpoint. All 272 tensors are F32;
the weight payload grows from 98.87 MiB to 513.13 MiB. Its SHA-256 is
`7c06c7de4104b962ec94ecd3ca6e737410435851130e8411d5622940fd59d663`.
It does not recover information lost during quantization, and its passing result
does not approve replacing the serving model.

## Root-cause attribution and remaining uncertainty

**Established:** the original discrepancy exists independently in upstream
execution. Full clearing/replay and cancellation followed by ID reuse are
repeatable in the recorded same-chunk controls. Positive batch-token indices
and negative compact-output indices agree exactly for every captured output,
including two distinct concurrent sequences. Explicit positions, requested
output rows, causal attention and sequence-copy position ranges were checked.

**Supported by controls:** arithmetic/precision and execution-shape sensitivity
are material contributors. Expanding weights to F32 with the same control build
reduces the worst discrepancy from approximately 0.98 to 0.0094; additionally
using F32 KV reduces it to approximately 0.0000277. Changing only Q4 KV to F32
does not resolve the failure. These comparisons change kernel selection as well
as storage precision, so they do not uniquely attribute the error to rounding
in one operator.

Relevant pinned implementation evidence:

- `ggml/src/ggml-blas/ggml-blas.cpp` selects suitable matrix multiplies at a
  32-column threshold, expands quantized weights to float and calls SGEMM.
- `ggml/src/ggml-cpu/ggml-cpu.c` defines Q4_K/Q6_K dot products against Q8_K
  activations and converts input activations for that path. Repacked and tiled
  implementations add further shape-dependent paths.
- `src/llama-context.cpp::output_resolve_row` maps positive indices through
  `output_ids`, matching the adapter and reproducer's indexing convention.
- `include/llama.h` documents sequence-copy ranges and whole-sequence removal;
  the reproducer uses those operations without project cache logic.

**Unresolved:** the exact first divergent operator/layer and the relative
contributions of activation quantization, accumulation, KV rounding and
attention kernels. One-token microbatches remove the basic chunk discrepancy,
but the varied fixture still fails seven truncate-and-replay comparisons at
0.571219921 after a partial prefix copy and removal of the saved sequence.
This cache-history-sensitive result must be investigated, not waved away as a
near-tie or treated as an approved one-token-microbatch workaround.

No upstream source was patched. No original F16/BF16 checkpoint or layer-level
trace was evaluated. There is no defensible enlarged Q4 or Metal tolerance yet.

## Matrix and metrics

Three explicit token fixtures have lengths 34, 132 and 189. Each covers chunks
1, 2, 4, 8, 16, 32 and 64, with eight comparisons per chunk:

- Fresh context/cache miss and full memory clear/replay.
- Full-prefix sequence copy with final-token replay; partial-prefix sequence copy.
- Final-token truncation/replay after the partial-copy history.
- Two concurrently batched sequences with distinct token streams, checked
  separately; the second intentionally reverses the token IDs as a mask control.
- Cancellation at a completed backend-call boundary, removal, and sequence-ID
  reuse with different tokens. This does not inject an asynchronous GPU fault.

Each output is compared with an isolated chunk-32 reference and with its
isolated same-chunk control. Every vocabulary entry is checked for finite values.
Metrics include maximum absolute error, mean absolute error, maximum relative
error using `max(abs(reference), 1e-6)` as denominator, cosine similarity, top-5
set overlap and deterministic **next-token** agreement. Relative error near zero
can be large; it is reported rather than used to conceal absolute error.

Across seven complete configurations there are **1,176 comparisons, 562 failing
the unchanged absolute bound**. These are correlated diagnostic comparisons,
not independent samples or a population failure-rate estimate. All recorded
next tokens agree despite the logit failures. Multi-token generation agreement
was not measured by this matrix and is not inferred from that result.

## Changes and design decisions

- `engine/tests/upstream_chunk_repro.cpp`: minimal original-fixture control.
- `engine/tests/numerical_repro.cpp`: standalone matrix, with no cluster imports.
- `engine/CMakeLists.txt`: two optional real-backend diagnostic targets, each
  linked only to upstream llama. Production worker behavior is unchanged.
- `scripts/numerical-matrix.py`: bounded execution, exclusive output directory,
  manifests, source snapshots, build flags, model/binary hashes and full JSONL.
  Missing rows, duplicates, nonfinite metrics or inconsistent exit status cannot
  be reported as a pass. Exit 0 means matrix pass, 1 numerical failure, 2 invalid
  or incomplete execution.
- `tests/unit/test_numerical_matrix.py`: six evidence-accounting regression tests.
- Phase 2 plan, README, architecture/status/investigation/test/reproduction docs
  and ADR 003 updated. The ADR proposes a separate upstream/adapter acceptance
  contract for external review; it does not activate new acceptance criteria.

The original strict test remains intact. Diagnostics intentionally do not stop
at the first tolerance failure, so all matrix outcomes are retained.

## Verification

| Test | Fresh result |
|---|---|
| Existing deterministic C++ | 22 passed, 0 failed |
| Existing extended real CPU | 23 passed, 1 failed, original gate unchanged |
| Existing Go with race detector | 19 passed, 0 failed |
| Existing process integration | 10 passed, 0 failed |
| Python accounting tests | 10 passed: 4 existing + 6 new |
| Existing ASan/UBSan C++ build | 22 passed, 0 failed |
| Existing TSan C++ build | 22 passed, 0 failed |
| Minimal upstream reproducer | Exit 1; max error 0.882731437683 |
| Seven standalone matrices | Six exit 1; F32-weight/F32-KV control exits 0 |

The new standalone numerical executable was built in CPU, Metal and CPU-control
configurations. Sanitizer results above cover the existing engine tests, not a
sanitized execution of the new llama-linked matrix. Go/process tests initially
hit sandbox localhost restrictions and passed when rerun with local socket
access. Sandboxed Metal could not create a command queue; the native rerun
offloaded all 31/31 reported layers and completed. Both unsuccessful environment
attempts are preserved and are not counted as numerical results.

## Evidence, benchmarks and limitations

Raw evidence is in `artifacts/phase2/`: per-configuration `matrix.jsonl`,
`summary.json`, `manifest.json`, upstream logs, build caches and source snapshots;
combined `matrix.csv`; original test/build logs; and minimal-reproducer output.
`prior-results.tar.gz` preserves the prior test logs. Fresh integration logs were
copied into Phase 2 evidence and the historical files restored. All **238**
pre-existing evidence files match their saved SHA-256 values.

Host: Apple M5, 16 GiB, Apple Clang 21, macOS 26.5.2, per the native-run manifest.
Some sandboxed hardware probes were denied; their error status is retained.
These are correctness experiments, **not performance benchmarks**. The native
manifest records battery power; thermal conditions were not controlled. No
throughput, latency improvement, uncertainty interval or performance claim is
made from these runs. No paid resources, external PR or publication was used.

Three short fixtures and one small model do not establish an exhaustive logits
matrix. Long contexts, many concurrent sequences, held-out prompts, real GPU
faults, long-duration resource validation and original higher-precision weights
remain untested here. Multi-host deployment, new reliability campaigns, physical
paging, adaptive routing/scheduling and release/blog deliverables remain later
milestones; none is represented as completed.

## Next action

Keep M1 blocked. Trace the first divergent layer/operator using the minimal
fixture and passing F32-weight/F32-KV control, with special attention to the
microbatch-1 replay failure. Then either fix and regress the pinned serving
configuration, or submit the explicit alternative acceptance contract in
[ADR 003](decisions/003-numerical-acceptance.md) for review with held-out evidence.
Do not begin P1/P2 on the basis of the diagnostic F32 pass alone.
