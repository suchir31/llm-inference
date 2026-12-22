# P1/P2 execution plan

Status: **prepared, not executed**. P1 requires explicit approval of the P0.2
experimental contract. P2 requires a separate review after stable P1 evidence.
Original M1 numerical acceptance stays failing. No performance claim is implied.

## P1: matched baselines

### Freeze the experiment

Record model/library/source hashes, compiler/CMake flags, hardware, power and
thermal observations, available memory, exact argv, runtime contexts, batch and
microbatch, chunk policy, threads, GPU placement and cache policy. Primary local
configuration is the proposed native Metal envelope in the serving contract.
Keep CPU controls explicitly separate; do not pool CPU and Metal timings.

Require AC power, stable thermal conditions and sufficient available memory.
Start with one worker, measure resident/available memory, then admit a three-
worker experiment only if it stays inside a predeclared memory budget without
swap growth. Abort and label pressure/thermal excursions rather than silently
including them. No paid machines or multi-host claims.

Predeclare TTFT/TPOT SLOs (initial existing targets: 1,000 ms / 100 ms), load
levels, cache overlap, generation bounds, failure accounting and stopping rules.
Use a new workload set; P0.2 prompts are now validation evidence, not fresh
held-out calibration data. Separate calibration, tuning and final evaluation.

### Build a matched upstream pool

Prepare a pinned `llama-server` build and reproducible launcher for one and
three independent server processes. Match model, tokenized prompts, greedy
parameters, context limit, GPU layers, threads, logical/physical batches and
aggregate KV/memory budgets. Use identical arrival traces and worker counts.
Audit tokenizer/template/default-system behavior with explicit token IDs before
timing. Keep upstream RAM prompt-cache policy and native slot reuse explicit.

Place a minimal measured dispatch layer before the upstream pool, or measure
its network/dispatch overhead separately; do not charge a gateway/tokenizer hop
only to one side without reporting it. Match timeouts, retries and SSE parsing.
Record differences in scheduling and memory ownership that cannot be matched.
Validate real request accounting and output-length comparability before load.

### Comparisons and workloads

Compare naive single-request execution, current continuous batching, upstream
single server, matched upstream three-server pool, round robin, least loaded,
prefix-only and existing prefix-load. Keep fixed chunk 32 as the primary serving
configuration; scheduler adaptation and kernel changes are outside this approval.

Use open and closed loops; fixed and Poisson arrivals; uniform and Zipfian
prefixes; genuine multi-turn message histories; mixed prompt/output lengths;
bursts; abrupt and gradual prefix shifts; and explicit overlap ratios. Separate
cold caches, controlled warm placement and steady-state warm caches. Request
generation must be bounded and distinguish generator overload from rejection.

Run at least five alternating-order repetitions for primary comparisons. Choose
offered loads spanning below saturation through overload. Use enough successful
requests for meaningful tail estimates (target at least 1,000 per primary cell;
label any smaller pilot as unstable). Use paired run-level uncertainty intervals
or a documented bootstrap accounting for correlated requests; do not treat all
tokens as independent samples. Avoid tuning on final evaluation results.

### Measurements and acceptance

Record request/input/output throughput, p50/p95/p99 TTFT and TPOT, end-to-end and
queue latency, prefill timing, SLO goodput, hit rate/reused-token fraction, KV
usage/eviction, per-process RSS and system memory, cancellations, rejections,
failures and timeouts. Keep failed requests in denominators. Record output
lengths and hashes; disclose schedule-sensitive outputs and verify they do not
explain apparent speedups. Distinguish unavailable metrics from zero.

Instrumentation can be prepared after P1 approval, but each data-path change
requires regression and adapter-fidelity checks before measurement. Baseline
completion requires reproducible manifests/traces, validated accounting,
controlled resources, honest negative results and a review of comparison fairness.
No guaranteed improvement target is an acceptance criterion.

## P2: calibrated routing, design only until review

### Prediction model

Estimate per-worker TTFT as observed network overhead + pending-work delay +
uncached-prefill service time + decode interference + capacity/uncertainty cost.
Use bounded EWMA or length buckets for prefill/decode rates, with cold-start
priors, minimum sample counts, clamped rates and explicit sample ages. Separate
queue observations from execution time to avoid learning queue delay twice.
Define exactly when feedback is observed and how censored/failed requests are
handled. No heavyweight ML dependency.

### Reservations and worker state

Reserve predicted uncached tokens and request load atomically when selecting a
worker. Release reservations on completion, cancellation, failed dispatch or
retry, tagging them with generation and attempt. Reconcile observations with
reservations to avoid persistent double-counting. Generation changes invalidate
old rates, hints and reservations. Expired summaries trigger a conservative
least-load fallback; unhealthy/incompatible workers are ineligible.

Capacity-aware admission uses conservative context reservations. Preserve tenant
admission limits and bounded queues; do not prioritize hot prefixes indefinitely.
Define maximum wait/age escalation and measure starvation and per-tenant service.
Routing decisions and prediction errors need bounded-cardinality metrics and
structured explanations without recording private prompt content.

### Evaluation and ablations

First replay recorded metadata offline, then run controlled live experiments only
after P2 implementation approval and correctness checks. Compare against every
static policy, including the strongest baseline in each workload. Freeze model
parameters before final runs. Measure TTFT prediction MAE/p50/p95/p99 error,
calibration by prompt length/load, locality/congestion crossover, adaptation time,
routing overhead, SLO goodput, fairness, saturation and stale-summary sensitivity.

Independently remove locality, congestion estimation, KV pressure and online
calibration. Include cold-start, worker restart, delayed summaries and failed
dispatch; verify reservation cleanup and pre-output-only retry. Alternate order,
repeat at least five times for primary cells, report uncertainty and disclose
regressions. Any worker-kernel, chunk-size or cache-history policy change requires
a fresh numerical decision; this router plan does not authorize P3 scheduling.

## Review checkpoints

1. User/external review of P0.2 contract: authorize or reject limited P1.
2. Review matched-pool configuration and pilot accounting before primary P1 runs.
3. Review stable P1 results and the estimator/reservation design before P2 code.
4. Review unit/integration/failure checks before live adaptive experiments.
5. Review evidence and ablations before any improvement or release claim.
