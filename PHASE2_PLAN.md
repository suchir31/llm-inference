# Phase 2 execution plan

## Current status (2026-12-23)

This file preserves the original plan and historical session disposition below.
For completed work and current gates, see
[Implementation status](docs/IMPLEMENTATION_STATUS.md). Conditional P1 was approved
and its reduced campaign completed; the older awaiting-approval and not-started
statements below describe earlier sessions. The P6 overnight soak passed
(2026-12-22 23:01:59 to 2026-12-23 06:02:29, 64,200 requests, 0 failures;
host memory pressure "warning" in 191 of 214 windows, swap peak 17.4 GB);
multi-host was not executed. CUDA build and the CUDA correctness gate passed on one RTX 4090 (GPU 0) of a 2x RTX 4090 pod
(0 of 2,961 adapter-vs-direct failures); the 2-GPU pilot stays FAIL on client CPU (76.9%, limit 70%).
*Update 2026-12-25:* one 2x A40 session (user decision replacing the 2026-12-23 one): pilot PASS,
2gpu matrix 42/42 runs, routing at 2 GPUs with little or no clear gain (docs/GPU_RESULTS.md). The
RTX 4090 pilot stays FAIL. 4-GPU scaling is not tested. P7 is a draft (docs/P7_FINAL_REPORT.md). M1 still
fails; no release acceptance is implied.

## Scope and gates

Continue the existing implementation. Preserve the pinned dependencies, public API,
historical evidence and the strict `max_abs < 1e-3` real-model test. No external
publication or paid resources. A failed P0 stops correctness-dependent P1–P3 work.

| Order | Work | Acceptance / dependency | Principal risk |
|---|---|---|---|
| Audit | Read source, reports, ADRs and backend API; local Git baseline; rerun tests | Record exact results and preserve old artifacts | Historical reports are not fresh verification |
| P0 | Direct upstream reproducer; chunk, replay, copy, concurrent and ID-reuse matrix; CPU/Metal controls | Original gate passes, or explicit blocker report and proposed acceptance contract for review | Batch-dependent kernels, quantized activations, attention/cache defects |
| P1 | Matched sequential/batched/upstream one- and three-server baselines; richer workloads | P0 acceptance; >=5 alternating repetitions, controlled power/thermal/memory conditions, raw traces and uncertainty | Small samples, shared-host interference, unmatched cache budgets |
| P2 | Online TTFT estimator, reservations, uncertainty, fairness and explanations | P1 stable; unit/integration tests, held-out errors and strongest-baseline comparisons, ablations | Feedback loops, stale observations, herding |
| P3 | Optional SLO-aware chunk controller with fixed baseline | P0/P1 stable; bounded oscillation, cleanup, fairness and mixed-workload evaluation | Numerical dependence on chunk shape; decode starvation |
| P4 | Pluggable membership design and expanded fault tests | Preserve pre-output-only retry and generation fencing | Duplicate execution and interrupted streams |
| P5 | Physical KV feasibility report | Inspect actual memory/attention ownership; implementation only after prior gates and design approval | Invasive backend rewrite; conflating reference paging with model paging |
| P6 | Multi-host configuration and configurable 12–24 h soak | Local tests first; honestly label unavailable machines and unexecuted campaigns | Resource pressure and hardware availability |
| P7 | Experimental report, charts, release docs and blog draft | Evidence-backed results including regressions; explicit validation status | Unjustified speedup or release claims |

## Initial audit

- Existing core: C++ scheduler/reference KV/llama adapter and HTTP worker; Go
  admission/router/SSE gateway; standard-library Python lifecycle/tests/benchmarks.
- Reviewed README, architecture, status, both ADRs, numerical investigation,
  reproducibility and benchmark reports. The original 11-page architecture PDF is
  absent from the workspace and available attachments; the repository architecture
  document is the available specification summary.
- Upstream checkout is clean at `e1c548b6be9366e4186d13419877fcdf4cf3e9aa`.
  Positive `llama_get_logits_ith` indices refer to batch-token indices. Sequence
  copy/removal use position ranges; whole-sequence removal is supported. The
  adapter uses these documented conventions; this alone is not a correctness proof.
- CPU build: BLAS/repack/llamafile enabled, Metal off. Metal build enables all
  four. Existing numerical failure is not isolated by the original early-exit test.
- No Git existed. Initialized local baseline `b8391b7` after a source secret-pattern
  check and explicit staging. Excluded weights, dependencies, toolchains, local
  state, raw results and archives. Nothing published.
- Historical result archive and hashes are in `artifacts/phase2/`. Fresh logs go
  there; original numerical evidence is retained.

## P0 implementation order

1. Rerun deterministic, race, integration and original real-model tests.
2. Add a standalone CMake target linked only to upstream llama (no cluster code).
3. Record explicit token IDs and context settings; compare all vocabulary logits
   without stopping at the first tolerance failure.
4. Exercise chunks 1/2/4/8/16/32/64, distinct prompt lengths/content, clean
   contexts, cache miss/hit, full-prefix replay, sequence copy, mixed concurrent
   sequences and cancellation followed by ID reuse.
5. Vary physical microbatch, flash attention and CPU/Metal execution. Use available
   higher-precision controls only with clear provenance; dequantized weights are
   not original higher-precision model weights.
6. Report absolute/relative/mean error, cosine similarity, top-k overlap and
   next-token agreement, keeping logits tolerance decisive. Attribute root cause
   only as strongly as controls permit. Retain a failing exit status.
7. If unresolved, finish the blocker report and stop P1/P2 implementation.

## Session disposition

P0.2 follow-up: replay/operator attribution and held-out adapter/serving tests
are complete within the bounded diagnostic scope. The
[decision](docs/PHASE2_P02_DECISION.md) proposes CONDITIONAL fixed-configuration
Metal P1 measurement, awaiting explicit approval and external review. Original
M1 acceptance remains FAIL. The [P1/P2 plan](docs/P1_P2_EXECUTION_PLAN.md) is
prepared; no correctness-dependent optimization or performance run has begun.
The following bullets describe the preceding P0 session.

- **Implemented and tested:** independent minimal upstream reproducer, broader
  matrix executable, evidence runner and six evidence-accounting regression tests.
- **Experimentally validated:** exact independent reproduction of the original
  0.882731437683 error; seven configurations / 1,176 comparisons; a diagnostic
  F32-weight/F32-KV CPU control passes its 168 comparisons.
- **Blocked:** P0 / M1 acceptance for the pinned serving configuration. Exact
  operator-level attribution and a defensible Q4/Metal error budget remain open.
- **Awaiting review:** proposed separation of adapter equivalence and upstream
  numerical sensitivity in ADR 003. Original tolerance is unchanged.
- **Not implemented in Phase 2:** P1–P7 features, new performance claims or final
  release/blog deliverables. The required P0 stop condition applies.

See [P0 report](docs/PHASE2_P0_REPORT.md) for all milestone findings, modified
files, exact test results, evidence, limitations and the next action.
