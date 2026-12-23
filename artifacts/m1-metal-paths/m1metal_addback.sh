#!/bin/bash
set -u
W=/Users/suchir/Documents/projects/llm-inference-m1
A=$W/artifacts/m1-metal-paths/addback
mkdir -p $A; cd $W; : > $A/runs.txt
run() { local name=$1; shift
  env M1_GPU_LAYERS=99 "$@" ./build-m1-metal-patched/m1_kernel_diag models/model.gguf compare 1 2,3,4,8,9,16,19,20,32,128 4 1 > $A/$name.jsonl 2> $A/$name.stderr; r1=$?
  env M1_GPU_LAYERS=99 M1_KLOG=1 "$@" ./build-m1-metal-patched/m1_kernel_diag models/model.gguf compare 1 2,3,8,16,19,32 4 1 > /dev/null 2> $A/$name.klog
  echo "$name rc=$r1/$? env: $*" >> $A/runs.txt; }
run baseline-rebuilt
run e-pass-rebuilt     M1_FA_FORCE=vec M1_MM_FORCE_MV=1
run add-fa-switch      M1_MM_ONLY=none
run add-mma            M1_FA_FORCE=vec M1_MM_ONLY=mma
run add-mv-ext         M1_FA_FORCE=vec M1_MM_ONLY=ext
run add-mm-tensor      M1_FA_FORCE=vec M1_MM_ONLY=mm
run add-mm-simdgroup   M1_FA_FORCE=vec M1_MM_ONLY=mm GGML_METAL_TENSOR_DISABLE=1
