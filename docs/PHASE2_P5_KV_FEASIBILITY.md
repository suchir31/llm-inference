# P5: physical KV feasibility report (2026-12-22)

Scope: report only (plan: "inspect actual memory/attention ownership; implementation
only after prior gates and design approval"). No code changed for P5. Source is the
pinned llama.cpp `e1c548b6be9366e4186d13419877fcdf4cf3e9aa`, `src/llama-kv-cache.cpp`;
the worker is configured as in P1 (8 slots × 2048, `kv_unified = true`).

## Who owns what today

| Layer | Owner | Granularity | Sharing |
|---|---|---|---|
| Reference/fake backends | `engine/include/cluster/cache.hpp` `PagedCache` | 16-token blocks, refcounted, LRU | Physical, block-level. **Not used by the llama backend.** |
| llama backend (`llama_backend.cpp`) | llama.cpp unified KV cache | 1 cell = 1 token position, one buffer for all sequences | Physical, cell-level (below) |
| Prefix index in the adapter | `LlamaBackend::saved` | Whole retained prompts, at most 4 (`n_seq_max = slots + 4 = 12`) | LRU on whole entries |

Measured buffer: `llama_kv_cache: size = 540.00 MiB (24576 cells, 30 layers, 12/1 seqs),
K (f16) 270 MiB, V (f16) 270 MiB` (worker log). That is about 22.5 KiB per token.

## Findings

1. **Prefix sharing is already physical.** With `kv_unified`, `seq_cp` between
   sequences in the same stream copies no data: it adds the destination sequence ID
   to each matching cell's sequence set (`seq_cp`, lines 506–534). A prefix hit
   therefore costs metadata only, and shared cells are freed only when no sequence
   holds them. This is functionally what block-level paging would provide, at 1-token
   granularity.
2. **Attention cost follows the cache high-water mark, not each sequence's length.**
   `get_n_kv` returns `max(256, pad256(used_max_p1))` (lines 1316–1330): every
   sequence's attention scans all cells up to the highest occupied cell, masked. A few
   long or stale entries at high cell indices make every decode step more expensive.
   This is the main physical-layout inefficiency.
3. **No compaction.** The pinned version has no KV defragmentation (no `defrag` in
   `llama-kv-cache.cpp` or `llama-context.cpp`), so the high-water mark does not shrink
   while a high cell stays occupied.
4. **Per-sequence streams are not a drop-in alternative.** With `kv_unified = false`,
   cross-stream `seq_cp` copies buffer data and asserts full-range copies only ("seq_cp()
   is only supported for full KV buffers", lines 537–548). The adapter's partial-prefix
   reuse would break, and memory would be split into fixed per-sequence partitions.
5. **The retained-prefix limit is a configuration choice, not a hard limit.**
   `LLAMA_MAX_SEQ = 256`; the adapter uses `n_seq_max = slots + 4`, so at most 4 retained
   prompts. P1 overlap and popularity cells are therefore capped by 4 entries, not
   by memory: 24,576 cells hold far more than 8 active + 4 saved 2,048-token prompts.

## Options

| Option | Change | Expected gain | Risk | Recommendation |
|---|---|---|---|---|
| A. KV occupancy telemetry | Track used cells and high-water mark in the adapter; expose them in `/healthz` and metrics | Diagnosis only; shows when finding 2 matters | Low | **Do first** (small) |
| B. More retained prefixes | `n_seq_max = slots + R`, with R configurable (for example 16–32) and an eviction budget in cells | Higher prefix-hit rate on Zipf/popular workloads; no effect on unique prompts | Low–medium: more cells held means a higher high-water mark, which affects finding 2 | Worth a measured trial |
| C. Placement-aware eviction | Evict retained prefixes at the highest cell indices first, when the cost estimate favours it | Lower `n_kv`, so cheaper decode under mixed load | Medium; needs A to measure | Only after A shows a high-water-mark problem |
| D. Per-sequence streams | `kv_unified = false` | Bounded per-sequence attention | High: breaks partial prefix reuse (finding 4) | **No** |
| E. Real paged attention | Block tables and a paged-attention kernel inside llama.cpp (Metal and CPU) | Possibly 1.5–2× more sequences at the same memory | Very high: invasive upstream patch, new numerical validation for every kernel | **No** for Phase 2 |

All options except A change scheduling or cache placement. B and C change which cells
are attended (masked), not values, so they are expected to be numerically neutral.
Like P3, they would still need a held-out run before adoption.

## Recommendation

Phase 2 should not attempt physical paging. llama.cpp's unified cache already gives
physical, token-granular sharing. The practical levers are telemetry (A), then a
measured trial of more retained prefixes (B), then placement-aware eviction (C) if
telemetry shows the high-water mark drives decode cost. Each needs separate approval.
