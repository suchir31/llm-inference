# Benchmark report

This is an initial engineering experiment, not the final release performance study. All reported model results use the pinned Apache-2.0 SmolLM2-135M-Instruct Q4_K_M. **Fake backend throughput is not model throughput.** The numerical reference model is a correctness tool.

See [generated measurement tables](MEASURED_RESULTS.md) and `bench/results/*/{manifest.json,requests.jsonl,summary.json,memory.json}`. No speedup is inferred from fabricated or unexecuted measurements.

## Method

One Apple Silicon Mac, 16 GiB unified memory, 10 CPU cores; hardware, OS, power state and build flags are recorded in each manifest. CPU adapter uses four threads per worker, 128 batch tokens, 32-token prefill chunks, 2,048-token per-sequence context and greedy generation. Main traces use four closed-loop clients, 16 generated tokens, a fixed shared-prefix synthetic prompt, seed 42, six sequential warmups and two runs with reversed experiment order. Process restarts clear caches between configurations. The gateway's RTT includes its shared tokenization request.

Three workers share CPU, memory bandwidth and thermal limits. They are independent processes, not three independent machines. Warmup placement depends on routing; round robin warms all workers while locality policies can initially concentrate on one. The resulting cold misses are included in measurement and are part of the trace, but this is not a uniformly warm-cache comparison. A broader study must separate cold-cache placement, warm steady state and workload shifts.

TTFT starts at client send and ends at first content. TPOT is `(last_content-first_content)/(completion_tokens-1)`, using reported usage; raw inter-token gaps are retained. All failures are counted, not dropped. Goodput targets are declared before execution: TTFT ≤ 1,000 ms, TPOT ≤ 100 ms. RSS is sampled every 250 ms; summed process RSS can double-count shared pages. Thermal state was not measured. There was no Git repository initially; manifests honestly store `git_commit: null` plus a source-tree hash.

Two runs and 24–40 requests per run are insufficient for reliable p99 or broad causal conclusions. Reported standard deviations describe only these repetitions. No statistical significance is claimed. Default router rate/load parameters remain heuristic and are not a calibrated prediction model.

## Template discrepancy discovered and corrected

The first llama-server comparison had 132 prompt tokens versus 111 in our adapter. Inspection of the GGUF revealed a conditional default system message. llama.cpp's legacy C template helper classifies ChatML but does not evaluate that Jinja branch. The adapter now implements the pinned default-system behavior, validates the template, and uses a versioned pool fingerprint. Those early runs are retained under `bench/results/exploratory-template-mismatch/` and excluded from reported tables. This is why checking only model filename and temperature is insufficient for a fair benchmark.

The corrected server comparison pins the same commit, model, greedy options, eight active slots, 24,576 total KV tokens with a 2,048 per-slot cap, batch/ubatch 128, four CPU threads, unified KV, and no GPU layers. llama-server's separate RAM prompt cache is disabled; its native slot reuse remains available. Our adapter reserves four saved prompt sequence IDs; storage policies are inherently different. This is a one-worker gateway comparison; a matched pool of three llama-server instances is still unfinished. The `compare_server.py` script records exact baseline argv/build flags. Baseline RSS sampling is not yet wired to the launcher's process registry, so absent baseline memory is explicitly null.

## Interpretation and limits

Batching/cache experiments compare the same output budget and prompt trace. Prefix reuse removes redundant prefill but does not guarantee higher throughput on all workloads. Router policies must balance actual cache benefit against queueing. Negative locality results should not be hidden: short runs can favor round robin because it distributes cache warmup, and one-host resource contention can erase the theoretical gain from affinity.

Greedy quantized real-model execution is not promised bitwise invariant for arbitrary near-tie logits and batch shapes. Stable fixtures have output-equivalence tests; raw benchmark output hashes are retained to detect divergences. Full real-model logit-difference/near-tie characterization remains an unfinished acceptance gate. Fake/reference determinism and numerical tolerances are tested separately.

The short fake workload sweep exercises unique, shared, transcript-style multi-turn, skew, long prefill, changing prefixes and open-loop traffic. It validates harness operation, not model-quality/performance conclusions. `long-decode` requires increasing `--max-tokens` for a genuinely long output; the initial sweep's default 16-token cap should not be presented as that experiment.

## Failure evidence

`bench/results/failure/timeline.json` records a real process kill during gateway streaming, an explicit stream_interrupted response without DONE, health removal observed at 50 ms polling resolution, a successful request on surviving workers, replacement readiness, health restoration and post-restart success. Worker generation changes and cleanup are covered by process tests. One timeline is a demonstration, not a fault-tolerance percentile distribution.

## Reproduce and extend

```sh
./scripts/run-benchmarks.sh --backend llama --build build-real --suite engine --repeats 3
./scripts/run-benchmarks.sh --backend llama --build build-real --suite routing --repeats 3
# Build the exact upstream baseline, then compare:
cmake -S third_party/llama.cpp -B build-baseline -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF
cmake --build build-baseline --target llama-server -j 4
python3 bench/compare_server.py
python3 bench/report.py
python3 bench/failure.py
```

Remaining study: larger open-loop real-model saturation sweeps; held-out router calibration; matched three-server upstream pool; cold-start and thermal instrumentation; reliable p99 sample counts; multi-host tests; prolonged memory/throughput soak and repeated failure trials. Do not mark M4 complete until these acceptance gaps and independent reproduction are addressed.

## Negative metrics and completion accounting

Reanalysis of saved request traces, without new performance runs:

| Configuration | Completed / submitted | Output tokens | Mean TPOT ms | Median inter-token gap ms |
|---|---:|---:|---:|---:|
| Serial, cache off | 80 / 80 | 1,280 | 3.547 | 3.497 |
| Eight slots, cache off | 80 / 80 | 1,280 | 7.008 | 6.945 |
| Eight slots, cache on | 80 / 80 | 1,280 | 6.893 | 6.869 |
| Our one-worker gateway | 48 / 48 | 768 | 6.888 | 6.911 |
| Matched llama-server | 48 / 48 | 768 | 6.374 | 5.733 |

The no-cache batching comparison has about 2.14× throughput, but **1.98× mean TPOT**, and both mean TPOT and median gap rise. It is not a hidden retraction-tail effect. A multi-sequence decode iteration does more work while serving multiple requests; queue waiting falls while each admitted sequence can see slower token cadence. This is consistent with batching on shared CPU resources, but the current trace does not isolate every causal component.

Against llama-server, our mean TPOT is about 8.1% worse despite higher observed throughput. Its cold slot misses and different scheduling/cache policies affect wall-clock throughput and tail TTFT; one must not infer a universal efficiency win. Output counts match, but some real-model output hashes differ. The stricter logit comparison now fails: see [the numerical investigation](NUMERICAL_INVESTIGATION.md). This is a release blocker, not a metric to omit.

This project has no retraction/preemption or ratio-reset mechanism. The W1/W2 counts (0.5→5 and 38.5→96) supplied in a later message are not present in its evidence, so no causal analysis of those numbers is possible here. There is no basis to add retraction-aware suppression or adaptive retry thresholds to this code. Recommended design decision: retain bounded admission and decode-first scheduling, resolve numerical equivalence first, then use recorded queue-versus-token latency to choose a documented concurrency trade-off. Admission tuning would require a targeted experiment; it is not implemented speculatively.
