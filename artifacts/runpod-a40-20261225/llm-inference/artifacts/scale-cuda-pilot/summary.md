
### Case B

Primary: TTFT mean and p95. Secondary: TTFT p50, tok/s, prefix-hit rate. Medians over reps; every row reported, losses included.

| workers | req/worker | system | policy | n | **TTFT mean** | **TTFT p95** | TTFT p50 | tok/s | hit rate | TPOT p50 | TPOT p95 | E2E p50 | E2E p95 | failures | mean vs RR | p95 vs RR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8 | ours | least-loaded | 3 | 866.9 | 1344.8 | 1179.8 | 67 | 30% | 23.43 | 25.70 | 1388 | 1555 | 0 | — | — |
| 1 | 8 | upstream | least-loaded | 3 | 529.7 | 1311.6 | 296.7 | 70 | 80% | 61.20 | 98.86 | 1043 | 1940 | 0 | — | — |
| 2 | 8 | ours | least-loaded | 3 | 862.4 | 1374.5 | 1125.9 | 134 | 30% | 23.07 | 25.43 | 1333 | 1573 | 0 | — | — |
| 2 | 8 | upstream | least-loaded | 3 | 558.6 | 1442.7 | 314.2 | 129 | 80% | 68.12 | 116.49 | 1094 | 2149 | 0 | — | — |

"vs RR": change against ours round-robin at the same workers and load; positive = slower (a loss).
Hit rate: reused prompt tokens / prompt tokens (ours: gateway x_cluster.reused_tokens; llama-server: usage.prompt_tokens_details.cached_tokens, which includes prompts restored from its RAM cache).
