# Real-backend numerical release blocker

Status: **unresolved; do not claim real-model numerical equivalence is complete.** The stricter optional real-model suite intentionally exits nonzero. The tolerance is not relaxed to hide this result.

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
