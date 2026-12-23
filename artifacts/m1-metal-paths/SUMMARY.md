# M1 on Metal: kernel paths (diagnosis only, 2026-12-23)

Branch `diag/m1-metal-paths` (from `diag/m1-kernel-paths`), worktree `llm-inference-m1`.
Pinned llama.cpp `e1c548b6be9366e4186d13419877fcdf4cf3e9aa`, SmolLM2-135M Q4_K_M (tensor
types: 166 q5_0, 15 q8_0, 16 q4_K, 14 q6_K, 61 f32), Apple M5 (`has tensor = true`,
`simdgroup matrix mul. = true`). Same 132-token fixture and context as the strict M1 test /
`upstream_chunk_repro` (n_ctx 6144, batch = ubatch 128, 12 sequences, unified KV, flash auto,
4 threads). Threshold 1e-3 unchanged. **M1 is not marked passed by anything here.**

## Important scope note

The strict M1 test (`engine_tests`, `real_logits_template_and_prefix`) creates its backend with
`gpu_layers = 0` (`engine/tests/test_engine.cpp`), so its 0.882731 in the Metal build is a
**CPU** result. The Metal number here is the full-offload configuration (`n_gpu_layers = 99`)
used by the P0 matrix (`numerical_repro ... 99`), which reported 1 vs 32 = 0.032096863. This
diagnosis reproduces that value exactly.

## Already tested before (not repeated)

P0: Metal 1 vs 32 = 0.032097; 168-comparison matrix 143 failures. P0.2: Metal replay controls
(0.003525, 13/17 cases), held-out 38/51 strict failures and 2/51 trajectory changes.
Not tested before: Metal env toggles, Metal flash off, kernel forcing, Metal tensor trace.

## Builds (new directories)

- `build-m1-metal-pinned`: pinned source, same flags as `build-metal` (Release, shared,
  Metal + embedded library, BLAS Apple, Accelerate, llamafile, repack, native, OpenMP).
- `build-m1-metal-patched`: same flags, source = separate copy `../llm-inference-m1-llama`
  with `patches/all-diagnostic.patch`. With no `M1_*` variable set it is identical to pinned:
  baseline sweep identical, and the held-out `results.jsonl` is byte-identical to
  `artifacts/phase2-p3/check1-default/results.jsonl` in main.
- `build-m1-C-patched`: variant C flags (CPU only, no BLAS/Accelerate/llamafile/repack/
  KleidiAI, `armv8.2-a+dotprod+fp16`; runtime NEON, ARM_FMA, FP16_VA, DOTPROD) on the patched copy.

## Metal baseline (step 2)

1 vs N max abs logit difference, 3 repetitions each, identical every time (run-to-run noise 0;
1 vs 1 = 0 x3):

| N | 2 | 3 | 4 | 8 | 9 | 16 | 19 | 20 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| max abs | 0.006762 | 0.010877 | 0.010877 | 0.010877 | 0.007908 | 0.008760 | 0.025888 | 0.029426 | 0.032097 | 0.032097 | 0.032097 |

32, 64 and 128 agree because 132 = k x N + 4: the final logits always come from a 4-token chunk;
the larger chunks differ only through the KV cache they wrote.

## Batch-size-dependent Metal kernel choices (step 3)

| Choice | File:line (pinned) | Rule |
|---|---|---|
| MMA few-row matmul | `ggml-metal-ops.cpp:2838`, rule `ggml-metal-common.cpp:153` (`ggml_metal_op_mul_mat_use_mma`), min rows `:130` | src1 rows in [rows_min(type), 16]; rows_min 3 for q4_K/q5_0, 2 for q6_K/q8_0 |
| mul_mv_ext | `ggml-metal-ops.cpp:2857-2885` | rows 2..8 (q4_0/q5_0/q8_0...), 4..8 (K-quants), only if MMA not chosen |
| mul_mm | `ggml-metal-ops.cpp:2959`, rule `ggml-metal-common.cpp:35` | rows > 8 (in practice > 16, after MMA) |
| mul_mm tensor API | `ggml-metal-device.cpp:1015` (`use_tensor = has_tensor && !prec_f32`), `ggml-metal-device.m:1117` | M5 default; `GGML_METAL_TENSOR_DISABLE` turns it off |
| mul_mv | `ggml-metal-ops.cpp:3006` | everything else (1 row here) |
| Flash attention vec vs non-vec | `ggml-metal-ops.cpp:3321-3328` (`ne01 < 20`) | vec below 20 query rows |
| Flash attention tensor API | `ggml-metal-ops.cpp:3333`, used `:4006` | not selected for this model (log shows `nonvec`) |
| Op offload threshold | `ggml-metal-device.m:1301` (`GGML_OP_OFFLOAD_MIN_BATCH`, 32) | not relevant with full offload |

Logged kernels actually run (`klog/kernel-paths-by-size.txt`): 1 token: mul_mv + FA vec;
2 tokens: q4_K/q5_0 mul_mv, q6_K/q8_0 MMA, FA vec; 3-16: MMA, FA vec; 17-19: mul_mm tensor API,
FA vec; >= 20: mul_mm tensor API, FA non-vec. mul_mv_ext is never used by default on this model.

## Trace 1 vs 32 (step 4)

Traced logits equal the untraced value (0.032097), so the callback did not perturb execution.
Embedding, RMS norm and `attn_norm-0` are exact. **First differing tensor and first above 1e-3:
`Qcur-0` MUL_MAT, layer 0, 0.00504** (K 0.00526, V 0.00031) — the first matmul, on identical
inputs. With matmuls forced to mul_mv (FA switch left on), the first difference moves to the
flash-attention output `kqv_out-0` (2.2e-7) and first exceeds 1e-3 at `l_out-3` (0.00101).

## Results

Prefill tok/s = 132-token prompt in chunks of 128 or 32 (median of 5); "1-tok" = the same
prompt fed one token at a time (decode-like step rate, median of 5). Held-out = existing
`serving_validation ... p02-heldout.json 99`: strict failures / 51, trajectory changes,
integration failures / 3,915.

| Configuration | 1v32 | 1v128 | M1 (1v32 <= 1e-3) | Held-out strict / traj / integ | Prefill c128 | c32 | 1-tok |
|---|---|---|---|---|---|---|---|
| Metal baseline | 0.032097 | 0.032097 | FAIL | 38 / 2 / 0 | 12,267 | 4,977 | 509 |
| a1 fusion off | 0.032097 | 0.032097 | FAIL | 38 / 2 / 0 | 11,988 | 4,919 | 501 |
| a2 concurrency off | 0.032097 | 0.032097 | FAIL | 38 / 2 / 0 | (single run) | | |
| a3 graph optimize off | 0.032097 | 0.032097 | FAIL | 38 / 2 / 0 | (single run) | | |
| b flash attention off | 0.026625 | 0.026625 | FAIL | not run (suite has no flash switch) | 11,790 | 4,826 | 499 |
| c same FA kernel (vec) at every size | 0.029841 | 0.029841 | FAIL | 40 / 1 / 0 | 7,607 | 4,031 | 505 |
| d mul_mv for every matmul | 0.006351 | 0.006351 | FAIL | 35 / 1 / 0 | 1,762 | 1,682 | 480 |
| **e = c + d** | **0** | **0** | **PASS (diagnostic only)** | **36 / 0 / 0** | **1,616** | **1,555** | **507** |
| extra: tensor API off | 0.020348 | 0.020348 | FAIL | 38 / 0 / 0 | (single run) | | |
| CPU variant C, tiled FA (pinned behavior) | 0 | 1.087614 | PASS at 32 only | not run | 1,005 | 960 | 619 |
| CPU variant C, non-tiled FA | 0 | 0 | PASS | not run | 970 | 953 | 630 |

For e, every tested size gives 0: 1 vs 2, 3, 4, 8, 9, 16, 19, 20, 32, 128. The env toggles
were confirmed from the init log (`use fusion/concurrency/graph optimize = false`,
`has tensor = false`, `flash_attn = disabled`) and kernel forcing from the M1K kernel log.
CPU timings here are from this tool and are not comparable with the prefill figures in
`../m1-kernel-paths/SUMMARY.md`, which were measured differently.

## Add-back (step 6): each path alone is sufficient

Starting from e (all 0), one size-dependent path restored at a time (`addback/`):

| Restored alone | 1v32 | Fails at |
|---|---|---|
| FA vec/non-vec switch (20) | 0.006351 | >= 20 tokens |
| MMA (2-16 rows) | 0.006417 | 2-16 tokens, and 32/128 via the final 4-token chunk |
| mul_mm, tensor API (default on M5) | 0.029960 | >= 9 tokens (MMA blocked, so 9-16 also use mul_mm) |
| mul_mm, simdgroup (tensor API off) | 0.018240 | >= 9 tokens |
| mul_mv_ext (not used by default here) | 0.006354 | 4-16 tokens |

## CPU at 64+ tokens (Part B, step 7)

Variant C with `M1_CPU_FA_NOTILE=1` (log: `M1K cpu_fa neq1=64|128 tiled->nontiled`): 1 vs 64 and
1 vs 128 drop from 1.08761405945 to **0**. Restoring tiling returns 1.08761405945 exactly.
Cost about 3% at chunk 128 (1,005 -> 970 tok/s).

## Proven vs suspected

Proven (this fixture, model, machine; on/off/on and add-back tests):
- Metal 1 vs N differences come from size-dependent kernel selection: MMA (2-16 rows), mul_mm
  (tensor API by default, > 16 rows) and the flash-attention vec/non-vec switch at 20 query
  rows. Each alone is sufficient to exceed 1e-3; removing all three gives 0 at every size tested.
- Fusion, concurrency and graph optimization do not contribute (no change).
- CPU variant C's remaining 1 vs 128 error is the tiled flash-attention path (>= 64 rows).
- Together with `../m1-kernel-paths/`: the CPU 1 vs 32 failure comes from size-dependent CPU
  kernels (i8mm two-row Q4_K/Q6_K, BLAS, Accelerate, llamafile, repack).

Suspected, not proven:
- The remaining 36/51 held-out strict failures under e (max 0.0271, all 8 scenarios) depend on
  cache history (prefix reuse, mixed batches, eviction), consistent with the P0.2 replay finding
  that KV cell placement changes results. Not tested here.
- That the per-kernel differences are accumulation-order/precision differences (e.g. f16
  staging in mul_mm) rather than defects. Kernel internals were not inspected.

## Cost and status

The only Metal configuration that passes 1 vs 32 (e) is about **7.6x slower at 128-token
prefill** (12,267 -> 1,616 tok/s) and 3.2x slower at 32-token chunks; the 1-token rate is
unchanged (509 vs 507). It does not pass the held-out suite (36/51 strict failures). It is a
diagnostic patch, not a serving change. **M1 stays FAIL** for the default CPU build, for Metal
and for serving.
