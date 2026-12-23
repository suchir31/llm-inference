# Load-client capacity and same-request checks (Mac, 2026-12-23)

Apple M5 Mac, branch `measure/client-cpu`. Server: `bench/sse_stub/main.go`, a Go stub that streams
responses in the gateway's chunk format (`-token-ms 4`; `-tokens 9` for the last run). It is used
because the fake cluster cannot serve Case B prompts fast enough: its reference attention over
about 5,000 byte tokens gives multi-second TTFT. Prompts: Case B
(`make_trace(20000, 900, tenants=16, **CASES['B']['trace'])`, 107 MB, not committed).

| Directory | Command (`run.py --url http://127.0.0.1:8082 --concurrency 32 --warmup 0 --timeout-ms 30000` plus) | req/s | failures | CPU per client process | total |
|---|---|---|---|---|---|
| p1-tok32 | `--processes 1 --duration-s 60` | 225.0 | 0 | 62.5% | 62.5% |
| p8-tok32 | `--processes 8 --duration-s 60` | 228.0 | 0 | max 9.8% | 77.4% |
| p8-tok9 | `--processes 8 --duration-s 30`, stub `-tokens 9` (trace used up at ~25 s, flagged) | 809.1 | 0 | max 10.5% | 82.5% |
| old-2000 | legacy path (no `--processes`), 2,000 rows, CPU by the old method (`old_method.py`) | 220.3 | 0 | 39.3% (old method) | — |
| new-2000 | `--processes 8`, the same 2,000 rows | 222.4 | 0 | max 8.4% | 66.2% |
| old-1req | legacy path, 1 request: the old method's fixed cost | — | 0 | 0.17 s CPU in 0.37 s | — |

The target was ≥ 122 req/s, twice the ≈ 61 req/s expected from 4 RTX 4090 workers. The client
reached 228 req/s, the stub's limit (32 tokens × 4 ms per response), at under 10% CPU per process.

`same-requests.json` shows that the old and new clients sent the same requests: ids 0–1999, the
prompt SHA-256 equal per id. `requests.jsonl.gz` holds both request logs. The unit test
`tests/unit/test_run_multiprocess.py` compares the full request bodies and headers. Each run
directory has `summary.json` (with `cpu` and `duration` for the new client) and `manifest.json`.
