# P1 summary (valid-host runs only; median across runs, run-level bootstrap 95% CI)

Pilot is one repetition and unstable. Fewer than five valid runs in a cell is labeled.


## primary

cells 48: valid 48, invalid 0, skipped 0; failed requests in valid runs 0

| target | cache | overlap | conc | rate | variant | runs | ok/req | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | out tok/s | goodput req/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| least-loaded | cold | 0.5 | 4 | 0 | fixed/medium/uniform/plain | 3 ⚠ | 600/600 | 73.4 [73.2–79.5] | 140.7 [130.5–162.6] | 5.49 [5.44–5.69] | 456.4 [441.3–458.8] | 16.6 [16.1–17.1] |
| least-loaded | warm | 0.5 | 4 | 0 | fixed/medium/uniform/plain | 3 ⚠ | 600/600 | 71.7 [65.9–73.8] | 108.8 [106.8–129.1] | 5.23 [4.91–5.58] | 501.9 [461.5–516.7] | 18.9 [16.7–18.9] |
| ours-one | cold | 0.5 | 4 | 0 | fixed/medium/uniform/plain | 3 ⚠ | 600/600 | 64.3 [63.7–65.7] | 106.0 [91.8–178.2] | 5.19 [5.04–5.26] | 524.2 [513.4–527.3] | 19.3 [18.7–19.8] |
| ours-one | warm | 0.5 | 4 | 0 | fixed/medium/uniform/plain | 3 ⚠ | 600/600 | 64.3 [63.5–65.3] | 89.3 [88.5–91.5] | 5.14 [5.10–5.16] | 523.1 [515.9–523.3] | 19.2 [19.1–19.4] |
| prefix-load | cold | 0.5 | 4 | 0 | fixed/medium/uniform/plain | 3 ⚠ | 600/600 | 62.9 [61.9–64.8] | 126.3 [120.8–129.5] | 5.42 [5.23–5.72] | 502.3 [482.8–515.7] | 18.2 [18.1–18.8] |
| prefix-load | warm | 0.5 | 4 | 0 | fixed/medium/uniform/plain | 3 ⚠ | 600/600 | 62.2 [59.5–62.7] | 94.4 [87.5–105.5] | 5.30 [5.16–5.44] | 518.2 [516.6–521.3] | 19.0 [18.8–19.3] |
| prefix-only | cold | 0.5 | 4 | 0 | fixed/medium/uniform/plain | 3 ⚠ | 600/600 | 63.1 [60.6–64.6] | 200.1 [123.3–204.5] | 5.37 [5.36–5.52] | 502.0 [492.6–507.5] | 18.4 [18.3–18.5] |
| prefix-only | warm | 0.5 | 4 | 0 | fixed/medium/uniform/plain | 3 ⚠ | 600/600 | 60.4 [60.0–62.5] | 84.2 [82.7–118.0] | 5.36 [5.34–5.46] | 514.2 [506.1–518.3] | 18.8 [18.6–19.0] |
| round-robin | cold | 0.5 | 4 | 0 | fixed/medium/uniform/plain | 3 ⚠ | 600/600 | 96.9 [95.7–97.8] | 130.9 [128.7–213.0] | 6.16 [6.10–6.17] | 419.4 [412.7–420.6] | 15.3 [15.2–15.5] |
| round-robin | warm | 0.5 | 4 | 0 | fixed/medium/uniform/plain | 3 ⚠ | 600/600 | 98.7 [97.4–99.3] | 126.4 [124.1–141.0] | 6.03 [5.84–6.04] | 417.4 [417.1–422.8] | 15.2 [15.2–15.5] |
| sequential | cold | 0.5 | 1 | 0 | fixed/medium/uniform/plain | 3 ⚠ | 600/600 | 55.2 [55.0–55.2] | 57.2 [56.2–62.3] | 2.48 [2.48–2.48] | 234.3 [233.1–238.1] | 8.6 [8.5–8.7] |
| sequential | warm | 0.5 | 1 | 0 | fixed/medium/uniform/plain | 3 ⚠ | 600/600 | 55.5 [55.3–59.3] | 58.7 [58.1–62.6] | 2.48 [2.46–2.87] | 234.8 [208.1–238.2] | 8.5 [7.8–8.6] |
| upstream-one | cold | 0.5 | 4 | 0 | fixed/medium/uniform/plain | 3 ⚠ | 600/600 | 22.5 [22.5–23.3] | 60.4 [60.1–127.8] | 4.20 [4.18–4.27] | 785.9 [768.4–793.8] | 28.5 [28.5–28.6] |
| upstream-one | warm | 0.5 | 4 | 0 | fixed/medium/uniform/plain | 3 ⚠ | 600/600 | 23.0 [22.7–23.5] | 54.9 [42.9–56.9] | 4.22 [4.16–4.26] | 792.8 [777.6–797.0] | 28.6 [28.6–29.0] |
| upstream-three | cold | 0.5 | 4 | 0 | fixed/medium/uniform/plain | 3 ⚠ | 600/600 | 30.4 [29.8–31.1] | 64.9 [62.8–117.1] | 4.93 [4.89–5.02] | 626.1 [614.0–626.5] | 22.6 [22.4–22.8] |
| upstream-three | warm | 0.5 | 4 | 0 | fixed/medium/uniform/plain | 3 ⚠ | 600/600 | 30.7 [30.4–30.9] | 54.5 [46.2–75.9] | 4.88 [4.87–4.97] | 627.2 [622.9–634.5] | 22.7 [22.7–23.1] |
