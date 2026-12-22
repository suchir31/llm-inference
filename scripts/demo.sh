#!/usr/bin/env bash
# One-command demo: build, start 3 workers + gateway, send a normal and a streaming request, stop.
#   ./scripts/demo.sh           fake backend, no model download (deterministic)
#   ./scripts/demo.sh --metal   real SmolLM2-135M on Apple Silicon Metal (downloads ~105 MB once)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [[ "${1:-}" == "--metal" ]]; then
  BUILD=build-metal
  [[ -x "$BUILD/worker" && -x "$BUILD/gateway" ]] || REAL=ON METAL=ON BUILD=$BUILD ./scripts/build.sh
  ARGS=(--build "$BUILD" --backend llama --gpu-layers 99)
else
  BUILD=build
  [[ -x "$BUILD/worker" && -x "$BUILD/gateway" ]] || BUILD=$BUILD ./scripts/build.sh
  ARGS=(--build "$BUILD" --backend fake)
fi
trap 'python3 scripts/cluster.py stop >/dev/null 2>&1 || true' EXIT
python3 scripts/cluster.py start --workers 3 "${ARGS[@]}"
echo "--- non-streaming request"
./scripts/smoke-test.sh
echo "--- streaming request"
curl -sN http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"cluster-model","messages":[{"role":"user","content":"Explain prefix caching briefly."}],"max_tokens":6,"stream":true}'
echo
echo "--- gateway metrics"
curl -s http://127.0.0.1:8080/metrics | grep -E "^cluster_gateway_(requests|completed|worker_healthy)"
echo "--- demo done (cluster stopped on exit)"
