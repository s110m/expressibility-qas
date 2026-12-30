#!/usr/bin/env bash
# Noisy evaluation (n=4157) at Qiskit's default mapping: 48 circuit-device pairs,
# ONE AT A TIME (each needs ~8 GB RAM). Relaunchable: saved results are skipped.
# --jobs stays at 4 for every run: the shots are seeded per worker chunk, so the
# worker count can change the sampled counts. Do not change it between arms.
cd "$(dirname "$0")/.." || exit 1
PY=${PYTHON:-python}   # set PYTHON to choose the interpreter
S=runs/mnist.four0123.train.searched.scratch
L=noise.opt2.setting0.u3cu3_s0.ldiff_blkexpand.blk8s1.1.1_diff7_chu3_sta40_seed42
SUF=r2_default
LOG=size_baseline/logs/eval_queue.log
say() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
fail=0; n=0
ev() { # device run-dir tag
  local out="$2/eval_results/mnist.four0123.eval.$1.noise.opt2.all.qiskit_layout.$SUF.json"
  n=$((n+1))
  [ -f "$out" ] && { say "SKIP $n/48 $1 $3"; return; }
  [ -f "$2/checkpoints/max-acc-valid.pt" ] || { say "MISSING checkpoint: $2"; fail=$((fail+1)); return; }
  local t0=$(date +%s)
  "$PY" examples/eval.py examples/configs/mnist/four0123/eval/$1/noise/opt2/all.yml --run-dir=$2 \
    --jobs=4 --result-suffix=$SUF qiskit.ignore_ckpt_layout=True run.workers_per_gpu=0 \
    > size_baseline/logs/eval/$1_$3_$SUF.log 2>&1 </dev/null
  local rc=$?
  if [ -f "$out" ]; then say "DONE $n/48 $1 $3 $(grep -o '"accuracy_percent": [0-9.]*' "$out") in $(( $(date +%s)-t0 )) s"
  else say "FAILED $n/48 $1 $3 rc=$rc"; fail=$((fail+1)); [ $fail -ge 3 ] && { say "STOP: 3 failures"; exit 1; }; fi
}
mkdir -p size_baseline/logs/eval
for d in quito belem athens; do
  for p in 057 084 099; do for i in 1 2 3; do ev $d ${S}.athens.${L}_sizerand_p${p}_d$i sizerand_p${p}_d$i; done; done
  for s in 200 201 202; do ev $d ${S}.athens.${L}_from-search$s express_$s; done
  for s in 100 101 102; do ev $d ${S}.$d.${L}_from-search$s super_$s; done
  ev $d ${S}.athens.noise.opt2.manual.u3cu3_s0.blk8s1.1.1_largest_seed42 largest
done
say "QUEUE ENDED: $n pairs visited, $fail failed"
