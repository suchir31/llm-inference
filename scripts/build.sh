#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"
REAL="${REAL:-OFF}"
BUILD="${BUILD:-build}"
if [[ "$REAL" == ON ]]; then python3 scripts/fetch-deps.py --llama --model; else python3 scripts/fetch-deps.py; fi
cmake -S engine -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DWITH_LLAMA="$REAL" -DGGML_METAL="${METAL:-OFF}"
cmake --build "$BUILD" -j "${JOBS:-4}"
ctest --test-dir "$BUILD" --output-on-failure
go -C gateway build -o "$ROOT/$BUILD/gateway" ./cmd/gateway
