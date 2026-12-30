#!/usr/bin/env bash
# Steps 2 and 3 of the round-2 evaluation: 45 circuit-device pairs at the enumerated
# mapping (r2_enum) and at noise-aware Qiskit level 3's mapping (r2_l3).
# Relaunchable. Evaluations run ONE AT A TIME with --jobs=4, as in eval_queue.sh.
# Where both methods pick the same mapping, the r2_enum result serves for both.
cd "$(dirname "$0")/.." || exit 1
export PY=${PYTHON:-python}   # set PYTHON to choose the interpreter
LOG=size_baseline/logs/map_queue.log; LD=size_baseline/logs/layout; mkdir -p $LD size_baseline/logs/eval
say() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
say "MAPPINGS start"
one() { b=$3; [ -f "$4/layout_selection/$b.json" ] || "$PY" examples/select_layout_by_success_rate.py --run-dir "$4" --backend $b > size_baseline/logs/layout/enum_$1_$2.log 2>&1 </dev/null; }
export -f one
"$PY" size_baseline/pairs.py | tr -d '\r' | xargs -P 5 -L 1 bash -c 'one "$@"' _
[ -f size_baseline/l3_layouts.json ] || "$PY" size_baseline/l3_layouts.py > $LD/l3.log 2>&1 </dev/null
"$PY" - > $LD/plan.txt <<'P' || { say "STOP: mapping plan failed"; exit 1; }
import json,sys
sys.path.insert(0,'size_baseline')
from pairs import pairs,BACK
L=json.load(open('size_baseline/l3_layouts.json')); enum=[];l3=[]
for t,d,r in pairs():
    j=json.load(open(f'{r}/layout_selection/{BACK[d]}.json')); q=L[f'{t}|{d}']
    assert j['n_layouts']==120 and j['arch']==q['arch'] and q['run_dir']==r,(t,d)
    f=lambda x:'['+','.join(map(str,x))+']'
    enum.append(('r2_enum',t,d,r,f(j['selected_layout'])))
    if q['layout']!=j['selected_layout']: l3.append(('r2_l3',t,d,r,f(q['layout'])))
for x in enum+l3: print(*x)
P
tr -d '\r' < $LD/plan.txt > $LD/plan.tmp && mv $LD/plan.tmp $LD/plan.txt
N=$(wc -l < $LD/plan.txt); say "MAPPINGS done; $N evaluations needed"
n=0; fail=0
while read -r suf t d r lay <&3; do
  n=$((n+1)); out="$r/eval_results/mnist.four0123.eval.$d.noise.opt2.all.$suf.json"
  [ -f "$out" ] && { say "SKIP $n/$N $suf $d $t"; continue; }
  t0=$(date +%s)
  "$PY" examples/eval.py examples/configs/mnist/four0123/eval/$d/noise/opt2/all.yml --run-dir=$r --jobs=4 \
    --result-suffix=$suf "qiskit.initial_layout=$lay" run.workers_per_gpu=0 > size_baseline/logs/eval/${d}_${t}_$suf.log 2>&1 </dev/null
  rc=$?
  if [ -f "$out" ]; then say "DONE $n/$N $suf $d $t $lay $(grep -o '"accuracy_percent": [0-9.]*' "$out") in $(( $(date +%s)-t0 )) s"
  else say "FAILED $n/$N $suf $d $t rc=$rc"; fail=$((fail+1)); [ $fail -ge 3 ] && { say "STOP: 3 failures"; exit 1; }; fi
done 3< $LD/plan.txt
say "QUEUE ENDED: $n of $N visited, $fail failed"
