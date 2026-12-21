#!/usr/bin/env bash
# Source from scripts after setting ROOT.
export GOCACHE="$ROOT/.tools/go-cache"
export GOPATH="$ROOT/.tools/gopath"
if [[ -x "$ROOT/.tools/go/bin/go" ]]; then export PATH="$ROOT/.tools/go/bin:$PATH"; fi
