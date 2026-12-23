#!/bin/bash
set -euo pipefail
W=/Users/suchir/Documents/projects/llm-inference-m1
A=$W/artifacts/m1-metal-paths
cd $W
FLAGS=(-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DWITH_LLAMA=ON -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON
       -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple -DGGML_ACCELERATE=ON -DGGML_LLAMAFILE=ON -DGGML_CPU_REPACK=ON
       -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DGGML_CPU_KLEIDIAI=OFF)
build() { # name srcdir
  local name=$1 src=$2
  cmake -S engine -B build-m1-$name "${FLAGS[@]}" -DLLAMA_SRC_DIR=$src > $A/cmake-$name.log 2>&1
  cmake --build build-m1-$name -j 8 --target m1_kernel_diag engine_tests serving_validation > $A/build-$name.log 2>&1
  grep -E "^(GGML_[A-Z_]+|LLAMA_SRC_DIR|CMAKE_BUILD_TYPE|BUILD_SHARED_LIBS|WITH_LLAMA):" build-m1-$name/CMakeCache.txt | grep -E "METAL:|BLAS|ACCEL|LLAMAFILE|REPACK|NATIVE|OPENMP|KLEIDI|LLAMA_SRC|BUILD_TYPE|SHARED|WITH_LLAMA" > $A/flags-$name.txt
  echo "$name built"
}
build metal-pinned $W/third_party/llama.cpp
build metal-patched /Users/suchir/Documents/projects/llm-inference-m1-llama
