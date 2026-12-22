# Verification evidence

## P0.2 verification

- Existing deterministic C++ 22/22, Go race 19/19, process integration 10/10,
  Python 14/14. The four new Python cases guard trace alignment and invalid
  comparisons. No upstream/production defect was patched.
- Original real CPU: 23 passed, 1 failed; original threshold unchanged.
- Held-out adapter fidelity: 3,915/3,915 exactly equal logits comparisons each
  on CPU and native Metal. Separate strict serving comparisons fail 35/51 CPU
  and 38/51 Metal; trajectories differ 17/51 CPU and 2/51 Metal.
- High-precision direct-upstream control: all 51 held-out comparisons pass,
  worst equal-history logit error `4.00543212890625e-05`.
- Real HTTP/SSE: six checks pass each on CPU and rebuilt Metal worker.

See [P0.2 decision](PHASE2_P02_DECISION.md) for the replay/operator evidence,
failed initial smoke attempts, exact scope and proposed conditional acceptance.
Sanitizers were run in P0 on the existing engine; P0.2 does not claim sanitized
execution of the new diagnostic targets or a new real GPU-fault campaign.

## Phase 2 verification

Fresh baseline: deterministic C++ 22/22; Go race tests 19/19; process integration
10/10; Python accounting 10/10 (four existing and six new); existing ASan/UBSan
and TSan engine tests each 22/22. The original extended real CPU suite remains
**23 passed, 1 failed**. Its strict test is unchanged.

Two new upstream-only executables build successfully. The minimal reproducer
fails at `0.882731437683`. Seven complete matrices contain 1,176 comparisons;
562 fail the unchanged `1e-3` bound. Only the diagnostic dequantized-F32/F32-KV
CPU configuration passes all 168 of its comparisons. See
[P0 report](PHASE2_P0_REPORT.md) for configuration-specific counts, environment
errors, sanitizer scope and remaining blockers. Logs are under
`artifacts/phase2/`; historical evidence below is retained unchanged.

## Historical verification

| Suite | Passed | Failed | Evidence |
|---|---:|---:|---|
| C++ deterministic | 22 | 0 | bench/results/engine-test.txt |
| ASan + UBSan | 22 | 0 | bench/results/asan.txt |
| TSan | 22 | 0 | bench/results/tsan.txt |
| Extended real CPU (includes deterministic cases) | 23 | **1** | bench/results/engine-real-test.txt; engine-real-stderr.txt |
| Go race tests | 19 | 0 | bench/results/go-race.txt |
| Three-process integration | 10 | 0 | bench/results/integration.txt |
| Python benchmark accounting | 4 | 0 | bench/results/python-unit.txt |

The real failure is `real_logits_template_and_prefix`: final prompt logits differ by up to 0.882731 between one-token and 32-token prefill on the long fixture, above the 1e-3 acceptance tolerance. Cached replay and two-sequence comparisons in that original build report zero maximum difference. See NUMERICAL_INVESTIGATION.md. This gate remains failing; it is not skipped or relabeled as a pass.

Native Metal successfully generated a chat completion. Its separate 24-request smoke benchmark had 24 completions and no errors. Real CPU performance runs completed all measured requests; completion is not proof of numerical equivalence.

Raw request-level timing and output hashes, dependency/build/hardware manifests, sampled memory, and failure timelines are included in `artifacts/benchmark-evidence-final.tar.gz`. The earlier `benchmark-evidence-initial.tar.gz` preserves the initial snapshot before the last numerical diagnostics. No paid GPU experiments were used. Local cluster processes have been stopped.
