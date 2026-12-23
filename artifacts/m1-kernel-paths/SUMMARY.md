# M1 kernel-path investigation (2026-12-22, branch diag/m1-kernel-paths)

Question: is M1 (1-token vs 32-token prefill on CPU, max logit diff 0.882731, limit 1e-3)
caused by batch-size-dependent CPU kernels in the pinned llama.cpp (e1c548b)?

**Answer (CPU only): yes.** With every batch-dependent CPU path that this fixture exercises below
64 tokens removed (variant C), 1-token and 32-token prefill give bit-identical logits and the
strict M1 test passes. The remaining error in variant B comes entirely from the Arm i8mm
two-row Q4_K/Q6_K dot-product kernel, which is chosen only when the batch has an even
number of tokens.

**This is a CPU strict-mode result for a diagnostic build only.** M1 is **not** passed for Metal,
for the default CPU build (`build-real`), or for serving. No threshold, test input, model or
llama.cpp commit was changed; no test was disabled.

## Results

Fixture: the existing 132-token M1 prompt; `upstream_chunk_repro` (unchanged) and the unchanged
`engine_tests` M1 test; 4 threads; flash attention auto. Prefill speed: median of repetitions 1-2 of
`m1_kernel_diag compare 32 128 4 3` (132 tokens; rough, not a benchmark).

| Variant | Flags (on top of `-DWITH_LLAMA=ON -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF`) | Max abs diff, 1 vs 32 | M1 strict | Prefill tok/s, chunk 128 / 32 |
|---|---|---|---|---|
| Control (= `build-real` flags) | BLAS (Apple) on, Accelerate on, llamafile on, repack on, KleidiAI off, native (`-mcpu=native+dotprod+i8mm+nosve+sme`) | **0.882731437683** | FAIL | 431 / 255 |
| A | `-DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF` | 0.780189514160 | FAIL (cached replay 0.71084) | 270 / 308 |
| B | A + `-DGGML_LLAMAFILE=OFF -DGGML_CPU_REPACK=OFF -DGGML_CPU_KLEIDIAI=OFF` | 0.824594497681 | FAIL | 105 / 233 |
| **C** | B + `-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16` | **0** | **PASS (CPU strict only)**; engine_tests 30/30 | 108 / 216 |
| D (extra, not in the requested list) | B + `-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16+i8mm` | 0.824594497681 | FAIL | 51 / 56 (slower than B; not investigated) |

Feature checks (`feature-check.txt`, runtime `system_info` in each `diag-32v1.jsonl`):
control defines `GGML_USE_ACCELERATE/BLAS/CPU_REPACK/LLAMAFILE` and builds `libggml-blas`;
A: no BLAS library, no Accelerate define, `REPACK = 1`; B: only `GGML_USE_CPU`, runtime still
`MATMUL_INT8 = 1 | SME = 1 | SME2 = 1`; C: `-march=armv8.2-a+dotprod+fp16`, runtime
`NEON | ARM_FMA | FP16_VA | DOTPROD` only (no MATMUL_INT8, no SME); D: `MATMUL_INT8 = 1`, no SME.
A first build attempt passed each flag list as one argument (zsh does not word-split) and was
discarded before any run (`invalid-first-attempt/`).

## Variant C, repeated and swept

- `upstream_chunk_repro` 3 times: 0, 0, 0. `m1_kernel_diag compare 32 1`, 3 repetitions: 0, 0, 0.
- Chunk 1 vs 2, 8, 16, 32: **0** at 4 threads and at 1 thread.
- Chunk 1 vs 128: **1.08761405945** (fails) at 4 threads and at 1 thread. Threshold: 33, 40, 48,
  56 exact; 64 (1.0876), 65 (1.0149), 96 (0.8255), 127 (0.8664) differ.

## Attribution

1. **i8mm two-row kernel (the M1 error left after BLAS/Accelerate/llamafile/repack are off).**
   With `__ARM_FEATURE_MATMUL_INT8`, Q4_K and Q6_K use `.nrows = 2` vec-dot kernels
   (`ggml/src/ggml-cpu/ggml-cpu.c`, type traits); `mul_mat` falls back to one row when the token
   count `ne11` (or the row split) is odd (`ggml-cpu.c:1577`). Test of that prediction on B and D:
   chunk 1 vs 3 and vs 33 (odd) = **0**; vs 2 and vs 4 (even) = **0.824594497681**. Removing
   i8mm (C) makes 1 vs 32 exact; adding it back without SME (D) restores the exact B error, so SME
   is not needed for it. The arithmetic difference inside the two kernels was not isolated.
2. **BLAS/Accelerate, llamafile, repack** (control -> A -> B) change the error value
   (0.8827 -> 0.7802 -> 0.8246) but removing them alone does not pass.
3. **Remaining in C at >= 64 tokens: tiled CPU flash attention.** `ops.cpp:9689` selects
   `ggml_compute_forward_flash_attn_ext_tiled` when the query count `neq1 >= GGML_FA_TILE_Q`
   (64, `common.h:9`), matching the 56/64 threshold. Trace of chunk 1 vs 128 on C
   (`C/trace-1v128.jsonl`, per-token rows of 2-D F32 tensors in graph order): token embedding and
   layer-0 `Qcur/Kcur/Vcur` are exact; **first difference: layer 0 attention output
   (`kqv_out-0`, reshape of the flash-attention result), 2.4e-7**; first above 1e-3: layer 1
   `ffn_gate-1` (MUL_MAT), 0.0031; logits 1.0876. (`node_1|GET_ROWS` differs but feeds an exact
   `node_2`; it is the unused branch noted in P0.2 and is excluded.) No kernel rewrite attempted.

## Cost and scope

C is about 4x slower than the control for a 128-token prefill on this CPU (108 vs 431 tok/s),
still not batch-invariant at >= 64 tokens, and was tested on one fixture, one model, one machine.
It is evidence of cause, not a proposed serving configuration.

Files: `build-real-flags.txt`, `control-flag-check.txt`, `feature-check.txt`, `flags-*.txt`,
`cmake-*.log`, `build-*.log`, per-variant `upstream_chunk_repro.json`, `engine_tests.log`,
`diag-32v1.jsonl`, `timing.jsonl`; `C/` repeats, sweeps, threshold, trace; `D-extra/`.
Tool: `engine/tests/m1_kernel_diag.cpp` (new; existing tests unchanged).
