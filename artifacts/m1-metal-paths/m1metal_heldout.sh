#!/bin/bash
set -u
W=/Users/suchir/Documents/projects/llm-inference-m1
A=$W/artifacts/m1-metal-paths/heldout
cd $W; mkdir -p $A
for cfg in baseline e-fa-vec-mm-mv; do
  extra=(); [ $cfg = e-fa-vec-mm-mv ] && extra=(M1_FA_FORCE=vec M1_MM_FORCE_MV=1)
  start=$(date +%s)
  env ${extra[@]+"${extra[@]}"} python3 scripts/record-numerical.py --output $A/$cfg -- \
    build-m1-metal-patched/serving_validation models/model.gguf tests/fixtures/p02-heldout.json 99 > $A/$cfg.console 2>&1
  echo "$cfg rc=$? seconds=$(( $(date +%s) - start ))" >> $A/runs.txt
done
