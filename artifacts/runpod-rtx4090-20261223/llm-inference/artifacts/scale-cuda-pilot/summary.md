
### Case B

Primary: TTFT mean and p95. Secondary: TTFT p50, tok/s, prefix-hit rate. Medians over reps; every row reported, losses included.

| workers | req/worker | system | policy | n | **TTFT mean** | **TTFT p95** | TTFT p50 | tok/s | hit rate | TPOT p50 | TPOT p95 | E2E p50 | E2E p95 | failures | mean vs RR | p95 vs RR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8 | ours | least-loaded | 1 | 388.0 | 630.1 | 524.7 | 146 | 30% | 10.92 | 12.18 | 617 | 733 | 0 | — | — |
| 1 | 8 | upstream | least-loaded | 1 | 767.5 | 2872.9 | 404.0 | 58 | 72% | 53.48 | 115.55 | 1102 | 3275 | 0 | — | — |
| 2 | 8 | ours | least-loaded | 1 | 409.5 | 755.7 | 519.9 | 275 | 30% | 10.68 | 11.97 | 619 | 844 | 0 | — | — |
| 2 | 8 | upstream | least-loaded | 1 | 817.7 | 2583.9 | 383.9 | 130 | 61% | 28.64 | 93.10 | 805 | 3482 | 0 | — | — |

"vs RR": change against ours round-robin at the same workers and load; positive = slower (a loss).
Hit rate: reused prompt tokens / prompt tokens (ours: gateway x_cluster.reused_tokens; llama-server: usage.prompt_tokens_details.cached_tokens, which includes prompts restored from its RAM cache).
