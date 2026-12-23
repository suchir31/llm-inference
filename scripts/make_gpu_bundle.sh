#!/usr/bin/env bash
# Build the self-contained source bundle for a fresh Linux CUDA host (run on this Mac).
# Contents: committed tree at HEAD + pinned llama.cpp source + the two vendored headers,
# with MANIFEST (commits and SHA-256). No build outputs, models, artifacts or secrets.
# Usage: scripts/make_gpu_bundle.sh   ->  dist/llm-inference-gpu-<commit>.tar.gz
set -euo pipefail
cd "$(dirname "$0")/.."
PIN=e1c548b6be9366e4186d13419877fcdf4cf3e9aa
[ -z "$(git status --porcelain)" ] || { echo "commit first: working tree is not clean" >&2; exit 1; }
[ "$(git -C third_party/llama.cpp rev-parse HEAD)" = "$PIN" ] || { echo "third_party/llama.cpp is not at $PIN" >&2; exit 1; }
[ -z "$(git -C third_party/llama.cpp status --porcelain)" ] || { echo "third_party/llama.cpp has local changes" >&2; exit 1; }
HEAD=$(git rev-parse HEAD); SHORT=$(git rev-parse --short HEAD)
STAGE=$(mktemp -d); trap 'rm -rf "$STAGE"' EXIT
R="$STAGE/llm-inference"; mkdir -p "$R/third_party"
git archive HEAD | tar -x -C "$R"
git -C third_party/llama.cpp archive --prefix=third_party/llama.cpp/ HEAD | tar -x -C "$R"
cp third_party/httplib.h third_party/json.hpp "$R/third_party/"
sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
{
  echo "repo_commit $HEAD"
  echo "llama_cpp_commit $PIN"
  echo "httplib.h $(sha third_party/httplib.h) cpp-httplib 0.18.3"
  echo "json.hpp $(sha third_party/json.hpp) nlohmann/json 3.11.3"
} > "$R/MANIFEST"
mkdir -p dist
OUT="dist/llm-inference-gpu-$SHORT.tar.gz"
# No macOS metadata: COPYFILE_DISABLE stops ._ AppleDouble files; --no-xattrs/--no-mac-metadata (bsdtar)
# stop LIBARCHIVE.xattr.* pax headers (com.apple.provenance), which GNU tar on the host warns about.
COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata -czf "$OUT" -C "$STAGE" llm-inference
# Check the archive headers themselves (a text grep would match this script, which is in the bundle).
if ! python3 - "$OUT" <<'PY'
import sys, tarfile
bad = [m.name for m in tarfile.open(sys.argv[1]) if any('xattr' in k for k in m.pax_headers) or '/._' in m.name]
print(f'bundle metadata check: {len(bad)} entries with xattr headers or ._ files', *bad[:5], sep='\n  ')
sys.exit(1 if bad else 0)
PY
then rm -f "$OUT"; exit 1; fi
echo "bundle: $OUT ($(du -h "$OUT" | cut -f1)), sha256 $(sha "$OUT")"
echo "copy:   scp $OUT <host>:  then on the host: tar xzf $(basename "$OUT") && cd llm-inference && scripts/setup_cuda_host.sh pilot"
