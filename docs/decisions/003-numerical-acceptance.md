# ADR 003: separate upstream controls from serving acceptance

Status: diagnostic separation adopted; revised release acceptance **proposed,
awaiting external review**. Existing `max_abs < 1e-3` release criterion is unchanged.

## P1 approval, 2026-12-21

The user explicitly approved the CONDITIONAL experimental contract for limited
fixed-configuration Metal P1 performance evaluation. This supersedes the earlier
P1 stop/pending-approval statements below, which remain decision history.
It does **not** clear M1, replace its tolerance, approve release, authorize P2 or
adaptive scheduling, or permit dependency/quantization/cache-semantics changes.
The two P0.2 Metal trajectory divergences remain documented. Further kernel
investigation is out of scope unless a new serving integration defect appears.

P1 execution still requires valid host conditions. The initial host check found
battery power, substantial existing swap use and a busy background process; timed
model comparisons are blocked while those conditions persist. Harness development
and functional validation proceed under the approval.

## P0.2 extension: three explicit contracts

The [serving correctness contract](../SERVING_CORRECTNESS_CONTRACT.md) now
separates (A) mathematical/high-precision correctness, (B) adapter fidelity under
equivalent upstream operation histories and (C) serving invariants plus explicit
quantized schedule sensitivity. All proposed experimental acceptance remains
awaiting approval; this ADR does not authorize P1 or clear M1.

New evidence: the replay discrepancy begins with a tiny layer-0 attention
reduction difference on identical logical Q/K/V, after physical KV layout changes;
it exceeds `1e-3` at layer 10 under quantized execution. No serving/API defect was
identified. On seven held-out fixtures, 3,915 CPU and 3,915 Metal adapter/upstream
logit comparisons are exactly equal. Quantized serving trajectories still differ
in 17/51 CPU and 2/51 Metal comparisons; the F32 control passes all 51. See
[P0.2 decision](../PHASE2_P02_DECISION.md) for scope and limitations.

The proposed decision is CONDITIONAL for limited fixed-configuration Metal P1
measurement, subject to explicit approval and external review. It is not a
larger tolerance, an exemption for the original failing test, or approval for
adaptive optimization. Layer/operator investigation is bounded; original-model
precision, broader quality effects, faults and long-duration validation remain
open. The earlier proposal below is retained as decision history.

## Evidence

The exact 132-token chunk mismatch reproduces through upstream llama.cpp alone.
A matrix exercises cold execution, prefix copy/replay, mixed sequences and ID
reuse. CPU and Metal fail the existing contract. A dequantized-F32/F32-KV CPU
control passes; it is not the pinned Q4 serving configuration.

## Decision

- Retain the original failing test and a nonzero result for numerical failures.
- Distinguish runtime/incomplete-matrix errors from completed numerical failures.
- Do not fit a larger tolerance to the maximum of the observed failures.
- Do not substitute top-1/top-k agreement for full-logit validation.
- Do not silently switch production to one-token microbatches or F32 weights.
  Those choices change batching behavior, memory cost and the model fingerprint.
- Stop P1–P3 while the existing gate remains unaccepted.

## Proposed contract for review, not active

1. Validate adapter versus direct upstream execution with identical tokens,
   positions, sequence layout, output requests, KV state and execution settings,
   retaining the current `1e-3` maximum-absolute bound and finite-value checks.
2. Validate upstream schedule/precision sensitivity separately against a declared
   higher-precision control. Identify the responsible operator/path, select
   backend-specific error budgets on a calibration corpus, then freeze them
   before testing held-out lengths, content, cache histories and concurrency.
   Report absolute and relative metrics, near-zero denominators, ranking changes
   and generation divergence. No Q4/Metal error budget is justified yet.
3. Keep independent semantic checks for causal masking, namespace isolation,
   cleanup and reused sequence IDs. Explain the replay failure even if most
   one-token-microbatch cases match; do not classify it as harmless by default.
4. External approval is required before replacing the existing acceptance gate.
   Preserve its historical failure and label results under any new contract
   separately. A passing diagnostic configuration alone does not authorize P1.

## Trade-offs

This avoids misattributing upstream arithmetic sensitivity to the scheduler and
keeps infrastructure correctness distinct from model numerical stability. It
also delays performance work until the error budget is defensible. The small
current matrix cannot establish a universal tolerance or model-quality guarantee.
