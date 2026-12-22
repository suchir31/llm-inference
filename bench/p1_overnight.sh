#!/bin/zsh
# Unattended P1 chain: finish/redo primary, then crossover, load, workloads.
# Each stage is resumed up to 6 times (5 min apart) if the host gate aborts it.
cd "$(dirname "$0")/.."
LOG=artifacts/phase2-p1/overnight.log
echo "=== overnight start $(date)" >> $LOG
while pgrep -f "bench/p1_runner.py primary" >/dev/null; do sleep 30; done
for stage in primary crossover load workloads; do
  for attempt in 1 2 3 4 5 6; do
    echo "--- $stage attempt $attempt $(date)" >> $LOG
    python3 bench/p1_runner.py $stage --requests 200 --gate-retries 15 --resume --auto-purge >> artifacts/phase2-p1/$stage-console.log 2>&1
    rc=$?; echo "$stage attempt $attempt exit=$rc $(date)" >> $LOG
    [ $rc -eq 0 ] && break
    sleep 300
  done
done
python3 bench/p1_summarize.py >> $LOG 2>&1
echo "=== overnight end $(date)" >> $LOG
