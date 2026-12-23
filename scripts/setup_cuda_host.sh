#!/usr/bin/env bash
# One-command setup for a fresh Linux CUDA host (Ubuntu 22.04/24.04, NVIDIA driver installed).
# Run from the extracted bundle (scripts/make_gpu_bundle.sh):
#   scripts/setup_cuda_host.sh            # set up and print the estimate
#   scripts/setup_cuda_host.sh pilot      # set up, then run the 2-GPU pilot (bench/scale_cuda.py pilot)
#   scripts/setup_cuda_host.sh all        # set up, then the full matrix (bench/scale_cuda.py all)
#   scripts/setup_cuda_host.sh --check-bundle   # only verify the bundle (works on any OS)
# Installs only into the OS package manager (build tools) and ./.tools (Go, CMake). Never rents,
# pays, pushes or uploads anything; the only downloads are apt packages, Go 1.24.1 from go.dev
# (SHA-256 checked against go.dev's published list), CMake from PyPI if the system one is too old,
# and later the pinned model from Hugging Face (SHA-256 checked by preflight).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD; PIN=e1c548b6be9366e4186d13419877fcdf4cf3e9aa; GOVER=go1.24.1
say() { printf '\n== %s\n' "$*"; }
die() { printf 'SETUP FAILED: %s\n' "$*" >&2; exit 1; }

check_bundle() {
  [ -f MANIFEST ] || die "MANIFEST missing: run from an extracted bundle"
  grep -q "llama_cpp_commit $PIN" MANIFEST || die "MANIFEST llama.cpp commit is not $PIN"
  [ -f third_party/llama.cpp/CMakeLists.txt ] || die "third_party/llama.cpp missing"
  for h in httplib.h json.hpp; do
    want=$(awk -v f="$h" '$1==f {print $2}' MANIFEST)
    got=$( (sha256sum "third_party/$h" 2>/dev/null || shasum -a 256 "third_party/$h") | cut -d' ' -f1)
    [ "$want" = "$got" ] || die "third_party/$h SHA-256 mismatch"
  done
  [ -f tests/fixtures/p02-heldout.json ] || die "fixture missing"
  echo "bundle ok: $(grep repo_commit MANIFEST)"
}

if [ "${1:-}" = "--check-bundle" ]; then check_bundle; exit 0; fi
say "bundle"; check_bundle

say "host"
[ "$(uname -s)" = Linux ] || die "Linux required"
case "$(uname -m)" in x86_64) GOARCH=amd64 ;; aarch64) GOARCH=arm64 ;; *) die "unsupported CPU $(uname -m)" ;; esac
command -v nvidia-smi >/dev/null || die "nvidia-smi not found: install the NVIDIA driver (use a CUDA/Deep Learning image)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || die "nvidia-smi failed"
NGPU=$(nvidia-smi -L | wc -l)
[ -d /usr/local/cuda/bin ] && export PATH=/usr/local/cuda/bin:$PATH
command -v nvcc >/dev/null || die "nvcc not found: install the CUDA toolkit (12.x) or use an image that has it"
nvcc --version | tail -1
RAM_GB=$(awk '/MemTotal/ {printf "%.0f", $2*1024/1e9}' /proc/meminfo)
echo "GPUs: $NGPU, RAM: ${RAM_GB} GB, CPUs: $(nproc)"

say "packages"
SUDO=""; [ "$(id -u)" -eq 0 ] || SUDO=sudo
need=""
for c in g++ make git curl python3; do command -v $c >/dev/null || need="$need $c"; done
python3 -c 'import venv, ensurepip' 2>/dev/null || need="$need python3-venv"
if [ -n "$need" ]; then
  $SUDO apt-get update -y
  $SUDO apt-get install -y build-essential git curl ca-certificates python3 python3-venv
fi
mkdir -p .tools
# nproc and /proc/meminfo show the whole host inside a container; report the container's limits too
python3 -c 'import sys; sys.path.insert(0, "bench"); from scale_cuda import host_limits; c, r = host_limits(); print(f"available to this process (container limits applied): {c} CPUs, {r/1e9:.0f} GB RAM")'

say "cmake (>= 3.24 for CUDA architecture 'native')"
cm_ok() { command -v cmake >/dev/null && python3 - "$(cmake --version | head -1 | awk '{print $3}')" <<'EOF'
import sys; v = tuple(int(x) for x in sys.argv[1].split('.')[:2]); sys.exit(0 if v >= (3, 24) else 1)
EOF
}
if ! cm_ok; then
  python3 -m venv .tools/venv && .tools/venv/bin/pip install -q 'cmake>=3.28,<4'
  export PATH=$ROOT/.tools/venv/bin:$PATH
fi
cm_ok || die "cmake >= 3.24 not available"
cmake --version | head -1

say "go ($GOVER)"
if [ "$(.tools/go/bin/go version 2>/dev/null | awk '{print $3}')" != "$GOVER" ]; then
  F="$GOVER.linux-$GOARCH.tar.gz"
  WANT=$(curl -fsSL 'https://go.dev/dl/?mode=json&include=all' | python3 -c '
import json, sys; f = sys.argv[1]
print(next(x["sha256"] for r in json.load(sys.stdin) for x in r["files"] if x["filename"] == f))' "$F")
  curl -fsSL -o ".tools/$F" "https://go.dev/dl/$F"
  echo "$WANT  .tools/$F" | sha256sum -c - || die "Go download SHA-256 mismatch"
  rm -rf .tools/go && tar -C .tools -xzf ".tools/$F" && rm ".tools/$F"
fi
export PATH=$ROOT/.tools/go/bin:$PATH GOCACHE=$ROOT/.tools/gocache GOPATH=$ROOT/.tools/gopath
go version

cat > .tools/env.sh <<EOF
# source this before running bench/scale_cuda.py by hand
export PATH=$ROOT/.tools/go/bin:$ROOT/.tools/venv/bin:/usr/local/cuda/bin:\$PATH
export GOCACHE=$ROOT/.tools/gocache GOPATH=$ROOT/.tools/gopath
EOF

say "plan"
python3 bench/scale_cuda.py estimate
echo
echo "setup ok. Next: 'source .tools/env.sh', then 'python3 bench/scale_cuda.py pilot' (2+ GPUs, >= 32 GB RAM)"
echo "or 'python3 bench/scale_cuda.py all' (4+ GPUs, >= 64 GB RAM). See docs/GPU_RUNBOOK.md."

case "${1:-}" in
  "") ;;
  pilot|all) say "scale_cuda $1"; exec python3 bench/scale_cuda.py "$1" ;;
  *) die "unknown argument: $1 (use pilot, all or --check-bundle)" ;;
esac
