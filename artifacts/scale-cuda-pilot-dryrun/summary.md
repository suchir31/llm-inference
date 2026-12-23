
### Case B

Primary: TTFT mean and p95. Secondary: TTFT p50, tok/s, prefix-hit rate. Medians over reps; every row reported, losses included.

| workers | req/worker | system | policy | n | **TTFT mean** | **TTFT p95** | TTFT p50 | tok/s | hit rate | TPOT p50 | TPOT p95 | E2E p50 | E2E p95 | failures | mean vs RR | p95 vs RR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8 | ours | least-loaded | 3 | 752.3 | 1222.3 | 921.4 | 95 | 25% | 22.87 | 29.14 | 1123 | 1815 | 0 | — | — |
| 1 | 8 | upstream | least-loaded | 3 | 211.9 | 820.5 | 79.7 | 244 | 70% | 17.13 | 23.20 | 299 | 1010 | 0 | — | — |
| 2 | 8 | ours | least-loaded | 3 | 1097.3 | 1955.6 | 1225.7 | 125 | 30% | 35.45 | 41.97 | 1412 | 2836 | 0 | — | — |
| 2 | 8 | upstream | least-loaded | 3 | 416.7 | 1614.5 | 152.3 | 298 | 63% | 25.87 | 32.02 | 489 | 1947 | 0 | — | — |

"vs RR": change against ours round-robin at the same workers and load; positive = slower (a loss).
Hit rate: reused prompt tokens / prompt tokens (ours: gateway x_cluster.reused_tokens; llama-server: usage.prompt_tokens_details.cached_tokens, which includes prompts restored from its RAM cache).

DRY RUN on one Mac (Metal, 135M model, 1 worker per case): functional check only, NOT performance.
