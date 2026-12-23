# Real-backend numerical release blocker

Status: **FAIL; cause identified (size-dependent kernels), accepted as a known limit for this release (2026-12-23); do not claim real-model numerical equivalence is complete.** The stricter optional real-model suite intentionally exits nonzero. The tolerance is not relaxed to hide this result.

## Kernel-path diagnosis and release decision (2026-12-23)

**Decision (user, 2026-12-23): M1 is accepted as a known limit for this release.** M1 stays
**FAIL**; the 1e-3 limit, inputs, model and llama.cpp commit are unchanged.

- **What the strict test measures.** It runs with 0 GPU layers in every build
  (`engine/tests/test_engine.cpp`), so 0.882731 is a CPU result, including in the Metal build.
  With full Metal offload (`n_gpu_layers = 99`), 1 vs 32 = 0.032097 (P0 matrix, reproduced).
- **Proven cause: size-dependent kernel selection** (diagnostic builds; on/off and add-back tests;
  one fixture, model and machine).
  - CPU: the i8mm two-row Q4_K/Q6_K kernel, used only for even token counts, alone reproduces a
    failure (0.824594); BLAS, Accelerate, llamafile and repack also change the error. With all of
    them off (variant C), 1 vs 2, 8, 16, 32 and the sampled sizes 33–56 are exact; at 64+ tokens tiled flash attention gives 1.0876,
    which drops to 0 when forced non-tiled and returns when tiling is restored.
  - Metal: MMA (2–16 tokens), mul_mm on the M5 tensor API (> 16 tokens) and the flash-attention
    vec/non-vec switch at 20 tokens. Each alone exceeds 1e-3; the first difference is layer 0's
    Q projection (0.00504) on identical inputs. Fusion, concurrency and graph optimization have
    no effect.
- **Cost of removing it.** Forcing mul_mv and vec flash attention at every size gives 0 for every
  size tested, but 128-token prefill drops from 12,267 to 1,616 tok/s (7.6x) and the held-out
  suite still has 36/51 strict failures (baseline 38/51; 0 trajectory changes vs 2). The
  remaining failures depend on cache history; suspected, not proven.
- **Evidence:** branch `diag/m1-kernel-paths` @ `6efe922` (`artifacts/m1-kernel-paths/`) and
  branch `diag/m1-metal-paths` @ `60af19d` (`artifacts/m1-metal-paths/SUMMARY.md`, patches in
  `patches/`), in the `llm-inference-m1` worktree; not merged. Diagnostic patches were applied
  only to a separate copy of llama.cpp.

## P0.2 attribution and acceptance proposal

The [P0.2 report](PHASE2_P02_DECISION.md) localizes the microbatch-1 replay case:
saved-sequence removal changes physical KV placement and padded attention extent
(256 to 512). Mapped layer-0 Q/K/V values match exactly, but attention reduction
differs by `5.960464477539063e-08`; quantized execution amplifies the error past
`1e-3` at `attn_out-10`, ending at `0.5712199211120605`. Upstream source selects a
split-KV CPU flash-attention path at the 512-row boundary. The trace reproduces
the uninstrumented error; no dependency patch or API misuse was identified.

Seven held-out fixtures extend to 1,470 prompt tokens and 128 generated tokens.
Adapter/direct-upstream logits match exactly across 3,915 comparisons per CPU
and Metal backend. Schedule/cache histories still change trajectories: 17/51
CPU and 2/51 Metal. All 51 high-precision controls pass. The
[three-part contract](SERVING_CORRECTNESS_CONTRACT.md) proposes limited Metal
P1 measurement only after explicit approval and external review. The original
strict gate remains failing; no adaptive optimization has begun.

## Phase 2 independent controls

The [P0 report](PHASE2_P0_REPORT.md) contains the new matrix and precision controls.
The standalone upstream-only reproducer returns `0.882731437683` for the exact
132-token fixture using fresh contexts. Neither project scheduling nor project
prefix caching is necessary to trigger the failure. CPU and native Metal fail
the unchanged `1e-3` contract. A diagnostic F32 expansion of the quantized weights
with F32 KV and selected CPU optimizations disabled passes the tested matrix;
this isolates a useful precision control, not an accepted production fix.

The historical investigation below is preserved. Its batch-kernel hypothesis now
has independent upstream and precision-control evidence, but attribution to a
specific faulty operator or accumulation path remains open.

## Historical investigation

The fixture renders the pinned SmolLM2 default-system template plus eight repeated instructions and a cache question (132 prompt tokens). It captures final prompt logits through the backend interface, independently of the scheduler and HTTP transport. Snapshot capture is disabled in normal serving. Comparisons cover cached replay, two-sequence batching, and prefill chunks of one token against 32-token chunks. The reference decoder's independent float64 comparisons pass at 1e-12.

Observed maximum absolute real-model logit differences on this Apple M5:

| Local CPU configuration | Cached replay | Two-sequence batch | One-token prefill |
|---|---:|---:|---:|
| Original: BLAS on, repack on, llamafile on, flash auto | 0 | 0 | 0.882731 |
| BLAS off; repack on | 0.710840 | Not reached | Not reached |
| BLAS off; repack off | 0 | 0.000009537 | 0.824594 |
| BLAS off; repack off; llamafile off | 0 | 0.000009537 | 0.824594 |
| Above, with flash attention disabled | 0 | 0.746563 | Not reached |

Early assertions intentionally stop a failed case, hence “not reached.” These are diagnostic CPU tests, not paid GPU experiments or throughput benchmarks. Saved intermediate evidence is in `bench/results/numerical-investigation/`; the original configuration is restored for serving and the final test log.

The pinned BLAS backend explicitly switches at 32 columns (`ggml/src/ggml-blas/ggml-blas.cpp`), and other CPU operators have batch-dependent implementations. This establishes a plausible execution-path sensitivity, **not a proven root cause**. Disabling candidate optimizations did not resolve all comparisons. Do not describe the discrepancy merely as a harmless near-tie: the magnitude needs investigation. The stable short-fixture greedy-output test still passes; it was insufficient to establish general equivalence. Real CPU and native Metal can generate text, but that does not clear this gate.

Recommended next investigation: compare this exact token fixture and its layer outputs against the pinned upstream single/batched execution paths, then use a higher-precision weight/activation reference to distinguish quantization-path effects from upstream sequence/attention defects. Preserve the failing fixture. Select a fixed, verified execution configuration or a tested backend revision only after identifying the cause. Do not change scheduling admission or add arbitrary retry thresholds to address a numerical execution discrepancy.

No speculative backend switch, tolerance increase, or unverified numerical fix has been adopted. Existing benchmark manifests describe the historical build flags and remain valid as measured timing observations, but they are not evidence of full output equivalence or release readiness.
