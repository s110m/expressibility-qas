#!/usr/bin/env bash
# Train the nine size-matched random circuits ONE AT A TIME. Relaunchable:
# finished runs (step-18400.pt present) are skipped.
# Usage: train_queue.sh ["YYYY-MM-DD HH:MM"]   laptop shutdown time; no run is
# started that is not expected to finish before it.
# Loader workers are 0: each worker reserves ~3 GB in this environment, and the
# sample order does not depend on the worker count (checked 2026-12-28).
cd "$(dirname "$0")/.." || exit 1
END=$([ -n "$1" ] && date -d "$1" +%s || echo 9999999999)
PY=${PYTHON:-python}   # set PYTHON to choose the interpreter
CFG=examples/configs/mnist/four0123/train/searched/scratch/athens/noise/opt2/setting0/u3cu3_s0/ldiff_blkexpand/blk8s1.1.1_diff7_chu3_sta40.yml
BASE=runs/mnist.four0123.train.searched.scratch.athens.noise.opt2.setting0.u3cu3_s0.ldiff_blkexpand.blk8s1.1.1_diff7_chu3_sta40_seed42
mkdir -p size_baseline/logs
LOG=size_baseline/logs/queue.log
say() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
done_() { [ -f "${BASE}_$1/checkpoints/step-18400.pt" ]; }
need=4800   # seconds a run is assumed to take until one has been measured
for t in $(cut -d'|' -f1 size_baseline/list.txt); do
  done_ $t && { say "SKIP $t (finished)"; continue; }
  [ $(( $(date +%s) + need )) -gt $END ] && { say "STOP before $t: not enough time before shutdown"; break; }
  t0=$(date +%s); say "START $t"
  "$PY" examples/train.py $CFG --gpu 0 --ckpt-dir=es_runs/manual_solution_$t \
    --run-dir-suffix=$t debug.seed=42 run.workers_per_gpu=0 > size_baseline/logs/train_$t.log 2>&1 </dev/null
  rc=$?; el=$(( $(date +%s) - t0 ))
  if done_ $t; then say "DONE $t in $((el/60)) min"; need=$(( el*115/100 )); else say "FAILED $t rc=$rc after $((el/60)) min"; break; fi
done
say "QUEUE ENDED: $(ls -d ${BASE}_sizerand_*/checkpoints/step-18400.pt 2>/dev/null | wc -l) of 9 complete"
