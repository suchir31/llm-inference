# Diagnostic llama.cpp patches (2026-12-23)

Applied to a separate copy of pinned llama.cpp e1c548b6be9366e4186d13419877fcdf4cf3e9aa
(`git archive` into ../llm-inference-m1-llama). The pinned source is never edited.
Diagnostic only; not for serving. With no M1_* variable set, the patched build gives
results identical to the pinned build (verified: baseline sweep identical).

Environment switches:
- M1_KLOG=1            log the chosen Metal matmul / flash-attention kernel per op, and CPU tiled FA
- M1_MM_FORCE_MV=1     Metal: every MUL_MAT uses mul_mv (the 1-token kernel)
- M1_MM_ONLY=mma|ext|mm|none   Metal: allow only that size-dependent matmul path; others use mul_mv
- M1_FA_FORCE=vec|nonvec       Metal: same flash-attention kernel at every size
- M1_CPU_FA_NOTILE=1   CPU: non-tiled flash attention at every size

Apply: cd <llama.cpp copy> && git apply all-diagnostic.patch
