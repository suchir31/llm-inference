#!/bin/bash
set -u
W=/Users/suchir/Documents/projects/llm-inference-m1
A=$W/artifacts/m1-metal-paths/experiments
mkdir -p $A; cd $W
run() { # name build env...
  local name=$1 b=$2; shift 2
  env M1_GPU_LAYERS=99 "$@" ./build-m1-$b/m1_kernel_diag models/model.gguf compare 1 2,32,128 4 2 > $A/$name.jsonl 2> $A/$name.stderr
  env M1_GPU_LAYERS=99 M1_KLOG=1 "$@" ./build-m1-$b/m1_kernel_diag models/model.gguf compare 32 128 4 1 > /dev/null 2> $A/$name.klog
  echo "$name rc=$? env: $*" >> $A/runs.txt
}
: > $A/runs.txt
run baseline         metal-patched
run a1-fusion-off    metal-patched GGML_METAL_FUSION_DISABLE=1
run a2-concur-off    metal-patched GGML_METAL_CONCURRENCY_DISABLE=1
run a3-graphopt-off  metal-patched GGML_METAL_GRAPH_OPTIMIZE_DISABLE=1
run b-flash-off      metal-patched M1_FLASH=off
run c-fa-vec         metal-patched M1_FA_FORCE=vec
run d-mm-mv          metal-patched M1_MM_FORCE_MV=1
run e-fa-vec-mm-mv   metal-patched M1_FA_FORCE=vec M1_MM_FORCE_MV=1
run x-tensor-off     metal-patched GGML_METAL_TENSOR_DISABLE=1
