
### Case B

Primary: TTFT mean and p95. Secondary: TTFT p50, tok/s, prefix-hit rate. Medians over reps; every row reported, losses included.

| workers | req/worker | system | policy | n | **TTFT mean** | **TTFT p95** | TTFT p50 | tok/s | hit rate | TPOT p50 | TPOT p95 | E2E p50 | E2E p95 | failures | mean vs RR | p95 vs RR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 4 | ours | least-loaded | 3 | 420.1 | 648.2 | 584.1 | 64 | 32% | 15.72 | 18.87 | 722 | 794 | 0 | — | — |
| 1 | 4 | upstream | least-loaded | 3 | 341.1 | 618.0 | 341.8 | 74 | 83% | 9.83 | 33.12 | 534 | 892 | 0 | — | — |
| 1 | 8 | ours | least-loaded | 3 | 866.9 | 1344.8 | 1179.8 | 67 | 30% | 23.43 | 25.70 | 1388 | 1555 | 0 | — | — |
| 1 | 8 | upstream | least-loaded | 3 | 529.7 | 1311.6 | 296.7 | 70 | 80% | 61.20 | 98.86 | 1043 | 1940 | 0 | — | — |
| 2 | 4 | ours | least-loaded | 3 | 427.1 | 781.5 | 531.8 | 128 | 32% | 15.04 | 21.39 | 661 | 932 | 0 | -4% | -17% |
| 2 | 4 | ours | prefix-load | 3 | 419.2 | 926.5 | 431.1 | 130 | 38% | 14.62 | 23.06 | 545 | 1085 | 0 | -6% | -1% |
| 2 | 4 | ours | prefix-only | 3 | 411.7 | 871.1 | 451.6 | 131 | 37% | 15.39 | 23.29 | 572 | 1015 | 0 | -7% | -7% |
| 2 | 4 | ours | round-robin | 3 | 443.7 | 937.7 | 449.2 | 122 | 32% | 16.31 | 23.15 | 568 | 1128 | 0 | — | — |
| 2 | 4 | upstream | least-loaded | 3 | 361.4 | 657.6 | 355.2 | 138 | 83% | 18.32 | 37.47 | 563 | 933 | 0 | -19% | -30% |
| 2 | 8 | ours | least-loaded | 3 | 862.4 | 1374.5 | 1125.9 | 134 | 30% | 23.07 | 25.43 | 1333 | 1573 | 0 | -3% | -23% |
| 2 | 8 | ours | prefix-load | 3 | 888.5 | 1591.6 | 1085.9 | 132 | 30% | 22.70 | 25.68 | 1285 | 1788 | 1 | -0% | -11% |
| 2 | 8 | ours | prefix-only | 3 | 823.7 | 1449.0 | 1071.2 | 139 | 34% | 23.30 | 25.79 | 1276 | 1643 | 0 | -7% | -19% |
| 2 | 8 | ours | round-robin | 3 | 890.2 | 1792.7 | 889.6 | 131 | 31% | 22.74 | 25.46 | 1078 | 2004 | 0 | — | — |
| 2 | 8 | upstream | least-loaded | 3 | 558.6 | 1442.7 | 314.2 | 129 | 80% | 68.12 | 116.49 | 1094 | 2149 | 0 | -37% | -20% |

"vs RR": change against ours round-robin at the same workers and load; positive = slower (a loss).
Hit rate: reused prompt tokens / prompt tokens (ours: gateway x_cluster.reused_tokens; llama-server: usage.prompt_tokens_details.cached_tokens, which includes prompts restored from its RAM cache).
