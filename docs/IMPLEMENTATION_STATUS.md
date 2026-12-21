# Implementation status

Specification: user brief plus the supplied 11-page `Distributed_LLM_Serving_Architecture.pdf`, reviewed in full. Initial repository was empty, with no Git metadata or AGENTS.md. Checklist records implemented features separately from release acceptance gates.

## M0 — feasibility and foundation
- [x] Hardware and compiler inspection: Apple Silicon arm64, 16 GiB, 10 cores, macOS 25.5.0; Apple Clang 21.0.0; CMake 4.5.1; Python 3.9.6.
- [x] Repository-local Go 1.24.1 toolchain; no global installation.
- [x] llama.cpp API inspected and pinned to e1c548b6be9366e4186d13419877fcdf4cf3e9aa.
- [x] Apache-2.0 SmolLM2 135M Q4_K_M model downloaded, checksum recorded in dependencies.json.
- [x] Successful CPU model inference, sequence batch/chunk equivalence and prefix reuse test.
- [x] CMake, Go, Python test infrastructure and dependency fetcher.
- [x] Native Metal build and actual chat smoke verified; a 24-request smoke benchmark is recorded.
- [ ] External design review (cannot self-certify).

## M1 — single-node engine
- [x] Fake, reference decoder and llama backends; backend-independent scheduler interface.
- [x] Bounded queues, conservative full-context reservations, rotating prefill and decode scheduling.
- [x] Continuous batching, cancellation, deadlines, sequence cleanup, UTF-8-safe streaming.
- [x] Owned fixed-size physical blocks, immutable full-block sharing, private tails, refcounts, LRU and collision-safe namespace checks.
- [x] Causal paged/contiguous attention tolerance tests (float64, 1e-12), cached logits and full-prefix replay.
- [x] Real sequence-copy prefix cache; no physical paging claim for llama.cpp.
- [x] Real backend failure quarantines context rather than continuing uncertain state.
- [x] 22 deterministic C++ cases, including partial backend failure and 200 concurrent submissions/cancellations. ASan/UBSan and TSan both pass on the final source.
- [x] Stable short-fixture real-model equivalence test passes.
- [ ] **BLOCKER:** stricter real logits test fails for one-token versus 32-token prefill (max absolute difference 0.882731 in the original CPU configuration). Do not clear M1 numerical acceptance; see NUMERICAL_INVESTIGATION.md.
- [ ] Exhaustive real-model logits tolerance matrix, injected physical GPU faults and long-duration resource validation.

## M2 — distributed routing
- [x] Three worker processes; static membership, readiness after warmup, generation IDs and health expiry.
- [x] Go chat/models/health/metrics; bounded admission and per-tenant counts.
- [x] Shared tokenizer service; token hash parity across worker/router.
- [x] Round robin, least loaded, prefix-only and prefix-load; stale-summary fallback and capacity penalty.
- [x] Go load-vs-locality example test and namespace/generation/failure tests.
- [x] Bounded open/closed-loop workload generator; fixed seeds, manifests, raw request results, RSS sampling.
- [x] Initial fake and real-model routing sweeps, two alternating runs; regressions disclosed.
- [ ] Online service-time calibration, routing prediction error report and broader saturation/crossover evaluation.

## M3 — failures
- [x] One pre-output retry; explicit error/no DONE after output; no stream splicing.
- [x] Client cancellation, deadlines, overload, graceful drain and process restart.
- [x] 19 Go tests pass under race detector; 10 process integration cases pass.
- [x] Recorded crash/interruption/replacement timeline in bench/results/failure.
- [x] Health detection/restoration observed through per-worker metrics at 50 ms polling resolution.
- [ ] Extended soak/memory-growth campaign, network partitions and repeated failure sweeps.

## M4 — release
- [x] Build/launch/stop/smoke/benchmark/failure scripts.
- [x] CI configuration, Compose fake-backend deployment and Prometheus config.
- [x] Architecture/API/reproducibility/failure docs and ADRs.
- [x] Benchmark harness unit tests (4 pass, including missing metrics versus zero).
- [x] Initial matched single-server comparison and report, including negative TPOT and routing results.
- [ ] Final release report and matched three-server upstream pool.
- [ ] Docker execution (Docker absent), independent clean-checkout reproduction and external reviewer sign-off.

## Known limits

Single host; no authenticated multitenancy, TLS, etcd, KV replication, request deduplication or transparent stream resume. Fake/reference results do not measure LLM performance. Reference model is fixed-weight, one layer/one head/dimension 8. Real backend uses deprecated but pinned public batch APIs. Internal JSON protocol differs from a generated protocol stack. Queue estimate and routing rate are uncalibrated starting heuristics. Synchronous backend calls can overshoot deadlines. Context/resource bounds are conservative. Small-sample benchmark p99 is unstable; no universal speedup or release-complete claim.

## Final disposition

M0 operational feasibility is demonstrated on CPU and Metal. M1 has substantial working functionality but its strict real-model numerical gate is not passed. M2/M3 have tested implementations and initial evidence, not a complete evaluation campaign. M4 is not release-ready. No PR or patch was submitted. No paid GPU was provisioned or used; all runs were local. Raw evidence is archived under artifacts/.

## Final verification counts

- Deterministic C++: 22 passed, 0 failed; also 22/22 under ASan+UBSan and 22/22 under TSan.
- Extended CPU real-model suite: 23 passed, 1 failed (includes the 22 deterministic cases).
- Go API/router: 19 passed, 0 failed with `-race`.
- Process integration: 10 passed, 0 failed.
- Python benchmark accounting: 4 passed, 0 failed.
- Native Metal chat smoke: successful; 24/24 benchmark requests completed.

Exact commands: `./scripts/build.sh`, `./scripts/test.sh`, and the sanitizer/real-model commands in REPRODUCIBILITY.md. The strict real-model command is expected to return nonzero until the documented blocker is resolved. No numerical test was disabled.
