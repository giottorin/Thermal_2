#!/bin/bash
# Overnight extras: waits for mega_v2s to drain, then fills gaps from the plan.
# Same idempotent convention: a run is skipped if its JSON artifact exists.
cd /Users/arina_1/PycharmProject/thermal2
PY=.venv/bin/python
V2=processed_v2s
LOG=runs/night_v2s.log

echo "night: waiting for mega queue to drain... $(date +%H:%M)" >> $LOG
while true; do
  if grep -q "MEGA_V2S DONE" runs/mega_v2s.log 2>/dev/null \
     && ! pgrep -f "mega_v2s.sh" >/dev/null \
     && ! pgrep -f "watchdog_v2s.sh" >/dev/null; then break; fi
  sleep 60
done
echo "=== NIGHT EXTRA $(date) ===" >> $LOG

run_missing () {  # $1=DATA_DIR $2=mode $3=seed $4=n $5=model $6=extra flags
  local tag="$1_$2_$5_s$3_n$4"
  [ "$6" = "noaug" ] && tag="${tag}_noaug"
  if [ -f "runs/${tag}.json" ]; then echo "skip $tag" >> $LOG; return 0; fi
  local args="--mode $2 --seed $3 --model $5"
  [ "$4" != "all" ] && args="$args --n $4"
  [ "$6" = "noaug" ] && args="$args --noaug"
  [ "$6" = "save"  ] && args="$args --save"
  echo ">>> $tag" >> $LOG
  if ! DATA_DIR=$1 $PY -m src.clf.train $args >> $LOG 2>&1; then
    echo "FAILED $tag" | tee -a runs/failed_v2s.txt >> $LOG
  fi
}

# 1) top architecture: mean±std needs seeds 1-3
for s in 1 2 3; do run_missing $V2 ft $s all efficientnet_b0; done
# 2) runner-up second seed
run_missing $V2 ft 1 all resnet34
# 3) complete the gray 4-seed set
run_missing processed_v2s_gray ft 3 all resnet18

# 4) cheap stats: bootstrap CI95 for every ft n=all run, from stored conf-mats
$PY - >> $LOG 2>&1 <<'EOF'
import json, glob
import numpy as np
from src.manual.stats import bootstrap_f1_cm
out = {}
for f in sorted(glob.glob("runs/processed_v2s*_ft_*_nall.json")):
    r = json.load(open(f))
    if "cm" not in r: continue
    cm = np.array(r["cm"]); n = int(cm.sum())
    flo, fhi, fpt = bootstrap_f1_cm(cm)
    rng = np.random.RandomState(0)
    d = rng.multinomial(n, (cm / n).ravel(), size=2000).reshape(-1, *cm.shape)
    s = np.trace(d, axis1=1, axis2=2) / n
    out[f.split("/")[-1][:-5]] = {"macroF1": fpt, "macroF1_ci95": [flo, fhi],
        "acc": float(np.trace(cm) / n),
        "acc_ci95": [float(np.quantile(s, .025)), float(np.quantile(s, .975))]}
    print(f"{f.split('/')[-1][:-5]}: F1={fpt:.3f} [{flo:.3f},{fhi:.3f}]")
json.dump(out, open("runs/bootstrap_v2s.json", "w"), indent=2)
EOF

$PY -m src.eval.aggregate >> $LOG 2>&1
echo "NIGHT_V2S DONE" >> $LOG
