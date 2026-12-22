# Proposed serving correctness contract

P1 update (2026-12-21): the user explicitly approved this limited experimental
contract for fixed-configuration Metal baselines. Original M1 remains FAIL;
independent release review is outstanding, and P2/adaptive scheduling remain
outside the approval. The original proposal below is preserved as history.

Status: **proposed, awaiting explicit approval**. Independent release review
also remains outstanding. This document
does not change the original `max_abs < 1e-3` test, mark M1 complete, or authorize
P1/P2. See [P0.2 decision](PHASE2_P02_DECISION.md) for measured evidence.

## A. Mathematical and high-precision correctness

- Reference paged versus contiguous causal attention retains its `1e-12`
  float64 comparisons, immutable-block ownership, refcount, namespace and
  sequence-isolation invariants.
- Real-model high-precision diagnostic comparisons retain finite-value checks
  and maximum absolute logit error strictly below `1e-3`. The tested control
  expands the pinned quantized weights to F32 and uses F32 KV with selected CPU
  optimizations disabled. It is not the original F32/BF16 checkpoint and is not
  an exact-arithmetic proof of model correctness.
- The original quantized chunk-equivalence gate remains an independently
  reported release gate. It is currently failing; neither token agreement nor
  the diagnostic control can convert it to a pass.

## B. Backend integration correctness

Compare adapter and direct upstream execution using the same pinned library,
model checksum, tokenizer output, positions, sequence IDs, batch ordering,
requested output indices, context capacity, KV type, GPU layers, thread counts,
chunk/microbatch sizes, cache copies/removals, eviction order and cancellation
boundaries. Copy logits before another decode can invalidate their pointers.

Acceptance requires finite logits and `max_abs < 1e-3` at **every** captured
output, identical next-token choices and identical reused-prefix lengths.
This bound is unchanged from the original test; it applies to an explicitly
different comparison. In P0.2, all 3,915 comparisons on CPU and all 3,915 on
Metal were exactly equal, with no added adapter error.

The validation driver independently invokes upstream memory operations while
mirroring the adapter's four-entry cache policy. Its operation log includes
tokens, namespaces, IDs and retained slots. A shared misunderstanding of upstream
semantics is still possible; high-precision serving controls and the replay/KV
investigation provide separate evidence. Pairwise agreement is not by itself a
proof of cross-request isolation.

## C. Serving behavior

Mandatory invariants, with no numerical exceptions:

- No cache hit across namespaces; no token/context overrun or stale sequence ID.
- Cached prefixes must match full token content and namespace. Recompute the
  final prompt token; do not return stale logits from an earlier request.
- Cancellation/release must reclaim request state. Cache eviction must preserve
  states still referenced by active sequences.
- The same submitted operation history must not introduce extra adapter error
  relative to upstream. Validate multiple concurrent token streams, cancellation,
  repeated ID reuse, cache hits/misses and eviction during active decoding.
- HTTP output must be valid UTF-8/SSE, with correct usage and one successful
  terminal marker. No stream splicing or retry after committed output. Backend
  errors continue to quarantine the context.

Quantized schedule invariance remains **unsupported**. A different batching,
chunking or physical cache history can change logits and eventually greedy
tokens, even with the same prompt. The held-out Metal run has two differing
trajectories out of 51 comparisons; CPU has 17. Those results must remain visible.
Exact replay is only assessed with equivalent full operation histories; do not
advertise globally deterministic text across request schedules.

For comparisons after the first generated-token difference, inputs have changed.
Report those logits separately from equal-history numerical error. Preserve
full token trajectories, first divergent position, top-1/top-2 margins, absolute
and mean errors, cosine similarity and top-k overlap. No larger absolute-error
threshold is being proposed for quantized schedule comparisons.

## Conditional experimental envelope

If explicitly approved by the user or designated reviewer, limited **P1 measurement only** may use the pinned Q4
model on native Metal, GPU layers 99, eight active slots, four saved-prefix slots,
2,048 tokens per slot, batch/microbatch 128, prefill chunk 32, four CPU threads,
unified F16 KV, flash auto and greedy generation. Keep existing bounded admission,
prefix reuse, continuous batching, cancellation and quarantine semantics.

This is an experimental infrastructure contract, not production/release
certification. Preserve the strict failure alongside performance results. Record
output trajectories/hashes and lengths; ensure output differences cannot create
a misleading throughput comparison. No application-quality claim follows from
the small model's generated text.

CPU remains a diagnostic/static comparator with its larger schedule sensitivity
clearly labeled. Neither CPU nor Metal is certified as schedule-invariant.
Do not change kernels, cache operation order, chunk controller, dependency pin,
KV representation or model under this approval. Such changes require fresh
validation and a separately reviewed acceptance decision. P2/P3 optimization,
physical paging and production/multi-host release remain blocked.

## Review and invalidation

Reviewers must accept or reject the distinction between integration fidelity and
quantized schedule invariance, the limited corpus (seven fixtures), the two
Metal trajectory changes, and the missing long-duration/GPU-fault evidence.
Record the decision explicitly. Keep `M1 numerical acceptance: FAIL` until its
original criterion passes or a separately approved replacement is documented
without relabeling the historical result.

Approval for exploratory P1 measurement is not independent release sign-off.
Replacing the original release criterion or declaring release readiness still
requires the external review recorded in the implementation plan.

Any adapter mismatch, nonfinite logit, unexplained cache-isolation failure,
stream integrity failure or new memory/resource defect blocks the proposed
experiment. A model/library/runtime configuration change invalidates this evidence
for the changed configuration. New acceptance budgets require calibration and
held-out validation before approval, not retroactive fitting to observed maxima.
