
### Case B

Primary: TTFT mean and p95. Secondary: TTFT p50, tok/s, prefix-hit rate. Medians over reps; every row reported, losses included.

| workers | req/worker | system | policy | n | **TTFT mean** | **TTFT p95** | TTFT p50 | tok/s | hit rate | TPOT p50 | TPOT p95 | E2E p50 | E2E p95 | failures | mean vs RR | p95 vs RR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 4 | ours | least-loaded | 3 | 370.7 | 592.3 | 460.3 | 92 | 27% | 14.27 | 17.60 | 615 | 1015 | 0 | — | — |
| 1 | 4 | upstream | least-loaded | 3 | 74.9 | 241.1 | 36.4 | 312 | 76% | 6.73 | 13.56 | 150 | 453 | 0 | — | — |
| 1 | 8 | ours | least-loaded | 3 | 752.3 | 1222.3 | 921.4 | 95 | 25% | 22.87 | 29.14 | 1123 | 1815 | 0 | — | — |
| 1 | 8 | upstream | least-loaded | 3 | 211.9 | 820.5 | 79.7 | 244 | 70% | 17.13 | 23.20 | 299 | 1010 | 0 | — | — |
| 2 | 4 | ours | least-loaded | 3 | 529.3 | 868.6 | 716.2 | 126 | 31% | 21.45 | 26.23 | 876 | 1461 | 0 | -7% | -9% |
| 2 | 4 | ours | prefix-load | 3 | 484.8 | 975.8 | 598.9 | 131 | 42% | 20.37 | 28.82 | 721 | 1444 | 0 | -15% | +2% |
| 2 | 4 | ours | prefix-only | 3 | 542.3 | 970.7 | 652.0 | 121 | 36% | 21.70 | 29.39 | 812 | 1561 | 0 | -5% | +1% |
| 2 | 4 | ours | round-robin | 3 | 568.0 | 957.5 | 707.0 | 117 | 29% | 23.28 | 31.44 | 931 | 1644 | 0 | — | — |
| 2 | 4 | upstream | least-loaded | 3 | 145.4 | 482.0 | 64.8 | 363 | 68% | 10.86 | 20.68 | 278 | 737 | 0 | -74% | -50% |
| 2 | 8 | ours | least-loaded | 3 | 1097.3 | 1955.6 | 1225.7 | 125 | 30% | 35.45 | 41.97 | 1412 | 2836 | 0 | -12% | -2% |
| 2 | 8 | ours | prefix-load | 3 | 1188.7 | 2190.8 | 1330.9 | 119 | 26% | 33.81 | 43.37 | 1628 | 2868 | 0 | -5% | +9% |
| 2 | 8 | ours | prefix-only | 3 | 1065.7 | 2103.6 | 1210.3 | 127 | 30% | 34.00 | 44.50 | 1463 | 2792 | 0 | -14% | +5% |
| 2 | 8 | ours | round-robin | 3 | 1245.2 | 2001.4 | 1507.4 | 117 | 28% | 35.82 | 44.41 | 1817 | 2906 | 0 | — | — |
| 2 | 8 | upstream | least-loaded | 3 | 416.7 | 1614.5 | 152.3 | 298 | 63% | 25.87 | 32.02 | 489 | 1947 | 0 | -67% | -19% |

"vs RR": change against ours round-robin at the same workers and load; positive = slower (a loss).
Hit rate: reused prompt tokens / prompt tokens (ours: gateway x_cluster.reused_tokens; llama-server: usage.prompt_tokens_details.cached_tokens, which includes prompts restored from its RAM cache).

DRY RUN on one Mac (Metal, 135M model, 1 worker per case): functional check only, NOT performance.
