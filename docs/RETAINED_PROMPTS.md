# Retained prompts: flag and numerical check (routing plan step 4)

The llama adapter keeps up to R whole prompts in cache sequences `slots..slots+R-1`
(LRU over whole prompts). R was hard-coded to 4. It is now a flag; **the default stays 4**.

- Worker: `--retained R` (1..16, default 4). Applies to the llama backend; the fake and
  reference backends use their own block cache and ignore it.
- Context: `n_seq_max = slots + R`, `n_ctx = (slots + R) * context` (unified KV).
  At 8 slots x 2048: R=4 -> 24,576 cells, R=8 -> 32,768 cells.
- `/healthz` reports `retained`; `serving_config` gains a `-r<R>` suffix only when R != 4,
  so default strings (`c32-b128-w0`) are unchanged and a gateway started with
  `-serving-config c32-b128-w0` rejects an R=8 worker.
- Harness: `serving_validation MODEL FIXTURES GPU [F32_CONTROL] [CHUNK] [BATCH] [WHOLE] [RETAINED]`.
  The harness mirror evicts at R; the direct reference context uses `n_seq_max = 8+R`,
  `n_ctx = (8+R)*2048`, the same as the adapter.

**All results on this Mac before this change were taken with 4 retained prompts.**

## Acceptance rule (fixed 2026-12-22, before any R=8 run)

Fixture `tests/fixtures/p02-heldout.json`, Metal (`GPU 99`), chunk 32, batch 128, no whole chunks.

1. R=4 (default arguments) output is byte-identical to P0.2
   (`artifacts/phase2-p3/check1-default/results.jsonl`, itself byte-identical to P0.2).
2. R=8 (`... 99 0 32 128 0 8`):
   - integration (adapter vs direct, same R): 0 failures;
   - multi-token failures <= 2 (P0.2: 2);
   - every scenario, against the existing limits (accepted 16 vs 32 in P0.2, as in P3 Check 1):
     max_abs (equal history) <= 0.064598, trajectory changes <= 1, next-token flips <= 1,
     min top-5 overlap >= 0.8, max margin change <= 0.018982.
   - Strict failures and evictions are reported, not gated (P0.2: 38/51 strict failures, 90 evictions).
3. Any criterion failing -> R stays 4, stop and report. No limit changes after seeing results.

## Results

(pending)
