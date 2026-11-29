#!/bin/bash
cd /Users/arina_1/PycharmProject/thermal2
PY=.venv/bin/python
for mode in probe ft; do
  for n in all 150 75 30; do
    for s in 0 1 2; do
      if [ "$n" = "all" ]; then $PY -m src.clf.train --mode $mode --seed $s >> runs/curve.log 2>&1
      else $PY -m src.clf.train --mode $mode --seed $s --n $n >> runs/curve.log 2>&1; fi
    done
  done
done
echo "CURVE DONE" >> runs/curve.log
