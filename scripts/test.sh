#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"
ctest --test-dir "${BUILD:-build}" --output-on-failure
go -C gateway test -race -timeout 60s ./...
python3 -m unittest discover -s tests/integration -v
python3 -m unittest discover -s tests/unit -v
