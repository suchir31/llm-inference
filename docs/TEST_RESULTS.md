# Verification evidence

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
