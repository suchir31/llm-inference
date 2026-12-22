#!/bin/zsh
# Fixed-worker P1 primary re-run: 3 repetitions (user decision 2026-12-21), 45 s cool-down, then queued follow-ups.
cd "$(dirname $0)/.."
D=artifacts/phase2-p1-fix; L=$D/primary-console.log; Q=$D/queue.log
echo "=== 3-rep chain start $(date)" >> $L
for i in $(seq 1 10); do
  until pmset -g batt | grep -q "AC Power"; do sleep 60; done
  caffeinate -is python3 bench/p1_runner.py primary --requests 200 --repetitions 3 --allow-fewer-repetitions \
    --cooldown-s 45 --gate-retries 15 --stop-after-skips 5 --resume --auto-purge --output $D/runs >> $L 2>&1
  left=$(python3 -c "
import json
rs=[json.loads(l) for l in open('$D/runs/primary/cells.jsonl')]
ok={r['name'] for r in rs if r['status']=='ok' and r.get('host_valid') and r['name'][:2] in ('r0','r1','r2')}
print(48-len(ok))")
  echo "attempt $i left=$left $(date)" >> $L
  [ "$left" -eq 0 ] && break
  sleep 120
done
echo "queue start $(date)" > $Q
P1_RUNS=$D/runs python3 bench/p1_summarize.py >> $Q 2>&1; echo "summary exit=$?" >> $Q
P1_RUNS=$D/runs P2_TAG=offline-eval-fixed-worker python3 bench/p2_offline_eval.py >> $Q 2>&1; echo "p2 eval exit=$?" >> $Q
until pmset -g batt | grep -q "AC Power"; do sleep 60; done
caffeinate -is python3 bench/p4_real_faults.py >> $Q 2>&1; echo "p4 exit=$?" >> $Q
echo "queue end $(date)" >> $Q
tail -20 $Q
