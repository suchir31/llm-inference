#!/bin/zsh
# Finish P1: wait for AC, then resume every stage (reruns invalid/skipped cells)
# until all cells are valid or 8 attempts per stage are used. Then summarize.
cd "$(dirname "$0")/.."
LOG=artifacts/phase2-p1/overnight.log
echo "=== finish start $(date)" >> $LOG
for stage in workloads primary crossover load; do
  for attempt in 1 2 3 4 5 6 7 8; do
    until pmset -g batt | grep -q "AC Power"; do sleep 60; done
    left=$(python3 -c "
import json,pathlib,sys;sys.path.insert(0,'bench');import p1_workloads as w
p=pathlib.Path('artifacts/phase2-p1/runs/$stage/cells.jsonl');ok=set()
if p.exists():ok={json.loads(l)['name'] for l in p.read_text().splitlines() if l.strip() and json.loads(l)['status']=='ok' and json.loads(l).get('host_valid')}
print(sum(1 for c in w.plan('$stage') if f\"r{c['repeat']}-c{c['cell']}-{c['target']}-{c['cache']}\" not in ok))")
    echo "--- $stage attempt $attempt: $left cells left $(date)" >> $LOG
    [ "$left" -eq 0 ] && break
    python3 bench/p1_runner.py $stage --requests 200 --gate-retries 15 --resume --auto-purge >> artifacts/phase2-p1/$stage-console.log 2>&1
    echo "$stage attempt $attempt exit=$? $(date)" >> $LOG
    sleep 60
  done
done
python3 bench/p1_summarize.py >> $LOG 2>&1
echo "=== finish end $(date)" >> $LOG
