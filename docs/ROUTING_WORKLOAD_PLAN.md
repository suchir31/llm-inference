# Routing workload redesign for the GPU scaling test (plan only, 2026-12-22)

Status: **plan; nothing rented.** Update 2026-12-22: R = 8 was **not accepted, cause not
established** (`docs/RETAINED_PROMPTS.md`); every case runs at **R = 4**. See "R = 4 plan" at the end.
Original status: plan; nothing implemented, nothing rented. Both cases below are fixed before
any GPU run, and both are reported whatever the results.

## Retained prompts per worker: 4 → 8

Today `LlamaBackend` keeps at most **4 retained prompts** per worker (LRU over whole
prompts; `n_seq_max = slots + 4`, `n_ctx = (slots + 4) × context`). llama-server with
`-np 8` keeps the last prompt of each of its 8 slots.

Change (not applied): `n_seq_max = slots + R` and `n_ctx = (slots + R) × context`, with R
configurable and default 4 (unchanged). R = 8 would match llama-server's 8 slot prompts.
`LLAMA_MAX_SEQ` is 256, so 16 sequences are allowed.

KV memory per worker (f16 KV; the n_ctx bound reserves a full context per retained prompt):

| Model | KV per token | R = 4 (24,576 cells) | R = 8 (32,768 cells) | Added |
|---|---|---|---|---|
| SmolLM2-135M (local) | 22.5 KiB (measured: 540 MiB) | 540 MiB | 720 MiB | **+180 MiB** |
| SmolLM2-1.7B (GPU plan; 24 layers, 32 KV heads × 64) | 192 KiB | 4.5 GiB | 6.0 GiB | **+1.5 GiB** |

Retained prompts share cells with the sequence they were copied from (`seq_cp` copies no
data), so actual use is only the cells the prompts occupy. Case B: 8 × ~1,100 = ~8,800
cells. With 8 active sequences at full context (16,384 cells), that needs the larger n_ctx.
A 1.7B worker with R = 8 needs about 7 GiB of GPU memory with weights (~1 GiB), so the
"at least 12 GB per GPU" requirement still holds.

Needs approval: it changes cache capacity, so the held-out numerical check and the
default 32/128 regression must be re-run.

## The two cases

Both use SmolLM2 chat prompts, Zipf popularity s = 1.2 across groups, 16 tenants, 32
output tokens, closed loop at 4 and 8 requests per worker, 1/2/4 workers, and the same
policies as the scaling plan.

| | Case A: fits in one worker | Case B: fits across 4 workers, not in one |
|---|---|---|
| Groups | 8 | 24 |
| Shared prefix | 141 tokens (current planned workload) | ~1,000 tokens (~780 words) |
| Prompt | 244 tokens | ~1,100 tokens |
| Prefix tokens in total | 1,128 | ~24,000 |
| One worker (R = 8) | all 8 prefixes fit (entries and tokens) | 8 of 24 entries; ~24k tokens ≈ a whole worker's KV |
| Four workers (R = 8) | — | 32 entries ≥ 24 groups; ~6k tokens per worker |
| Expected routing effect | small | large |

Generator change needed (not applied): `p1_workloads.make_trace` takes the number of
groups and shared-prefix length as parameters (today: 8 or 4 groups and `overlap × length`).

## Simulated prefix-hit rates

`bench/routing_sim.py`. Closed loop with equal service times; Zipf s = 1.2. Ours shows
R = 4 / R = 8. llama-server: 8 slot prompts per server, reusable only by an idle slot.
Upstream has no prefix-aware dispatch.

**Case A (8 groups):**

| Workers | Req/worker | Ours RR | Ours least-loaded | Ours prefix-only | Ours prefix-load | llama-server RR / LL |
|---|---|---|---|---|---|---|
| 1 | 4 | 72% / 100% | 72% / 100% | 72% / 100% | 72% / 100% | 65% |
| 1 | 8 | 72% / 100% | 72% / 100% | 72% / 100% | 72% / 100% | 25% |
| 2 | 8 | 72% / 100% | 72% / 100% | 100% / 100% | 88% / 100% | 25% |
| 4 | 4 | 72% / 100% | 72% / 100% | 100% / 100% | 94% / 100% | 66% |
| 4 | 8 | 72% / 100% | 72% / 100% | 100% / 100% | 93% / 100% | 25% |

**Case B (24 groups, ~1,000-token prefixes):**

| Workers | Req/worker | Ours RR | Ours least-loaded | Ours prefix-only | Ours prefix-load | llama-server RR / LL |
|---|---|---|---|---|---|---|
| 1 | 4 | 48% / 70% | 48% / 70% | 48% / 70% | 48% / 70% | 45% |
| 1 | 8 | 48% / 70% | 48% / 70% | 48% / 70% | 48% / 70% | 16% |
| 2 | 8 | 48% / 69% | 48% / 69% | 70% / 89% | 62% / 82% | 16% |
| 4 | 4 | 48% / 69% | 48% / 69% | 89% / 100% | 72% / 90% | 45% |
| 4 | 8 | 48% / 69% | 48% / 69% | 89% / 100% | 70% / 89% | 16% |

Uniform popularity (sensitivity, 24 groups): 4 workers, R = 8: RR/LL 34%, prefix-only
100%, prefix-load 74–76%, llama-server 4–20%.

## What this means for the comparison

- **Case A with R = 8:** every policy reaches ~100% hits, so routing differences come
  from load balance only. This is the control case: routing should help little.
- **Case B:** prefix-aware routing should matter (4 workers, R = 8: 100% vs 69% for
  RR/LL). A miss costs ~1,000 tokens of prefill, so the TTFT effect should be large.
- **llama-server is not cache-matched under load.** A slot reuses its prompt only when
  idle; at 8 requests per server, usually just the freed slot is idle, so hits fall to
  16–25%. Our retained prompts are separate from active sequences. Any TTFT advantage
  of ours over upstream in these cases may come from this cache design, not routing.
  Report hit rates (`cache_hit_token_ratio`) beside every latency.
- **Correction:** an earlier estimate (2026-12-22) gave llama-server ~99–100% hits. That
  model ignored slot occupancy. The figures above replace it.
- Simplifications: equal service times, no queueing-time model, prefix-load spill
  modelled as "≥ 2 more in flight than the least loaded". Real hit rates will differ;
  the run measures them.

## Before any GPU run (needs approval)

1. R configurable, set to 8 for both cases. Re-run the held-out check and default regression.
2. Generator parameters for groups and prefix length; Case A and Case B traces fixed and hashed.
3. `bench/scale_cuda.py`: run both cases; report hit rate with every row. Roughly doubles
   run count (120 runs, ~5.7 h, ~23 GPU-hours on one 4-GPU host).

## R = 4 plan (2026-12-22)

R = 8 failed its numerical check, so both cases run with **4 retained prompts per worker**.
Case B is unchanged (24 groups, ~1,000-token prefixes). **4 workers x 4 retained = 16
prompts < 24 groups: not every group fits, even with perfect routing.**

### Gate (fixed before the R = 4 simulation)

Simulate R = 4 hit rates for round-robin, least-loaded, prefix-only, prefix-load and
llama-server. **If prefix-load is not at least 10 points above round-robin in every
multi-worker Case B cell (2 and 4 workers x 4 and 8 per worker), stop and report** before
the KV check, metrics, matrix or dry run.

Prefix-load is modelled with the router's real cost, `uncached/prefill_rate + min(1000,
load x load_penalty)` with the gateway defaults (2 tokens/ms, 5 ms), which
`scale_cuda.py` uses; the earlier "2 more in flight" spill rule is retired. Sensitivity:
20 tokens/ms.

### GPU correctness rule (fixed 2026-12-22, before any GPU run)

- **Hard gate on CUDA:** adapter vs direct llama.cpp, same schedule, same R (4):
  **0 integration failures** (`bench/scale_cuda.py validate`; no comparisons = fail).
- **Reported, not gated on CUDA:** per-scenario margin change, next-token flips,
  trajectory changes, strict failures. The 0.018982 margin limit was measured on Metal with
  the 135M model and does not transfer to CUDA / 1.7B.
- This changes no Metal limit and no past result.
