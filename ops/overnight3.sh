#!/bin/bash
cd /Users/arina_1/PycharmProject/thermal2
PY=.venv/bin/python
while ! grep -q "NIGHT2 DONE" runs/overnight2.log 2>/dev/null; do sleep 60; done
{
echo "=== GRAY PROBE CURVE (12 runs) ==="
for n in all 150 75 30; do for s in 0 1 2; do
  if [ "$n" = "all" ]; then DATA_DIR=processed_gray $PY -m src.clf.train --mode probe --seed $s
  else DATA_DIR=processed_gray $PY -m src.clf.train --mode probe --seed $s --n $n; fi
done; done
echo "=== DENOISED ft small budgets ==="
DATA_DIR=processed_denoised $PY -m src.clf.train --mode ft --seed 0 --n 75
DATA_DIR=processed_denoised $PY -m src.clf.train --mode ft --seed 1 --n 75
DATA_DIR=processed_denoised $PY -m src.clf.train --mode ft --seed 0 --n 30
echo "=== GRAY ft n=30 ==="
DATA_DIR=processed_gray $PY -m src.clf.train --mode ft --seed 0 --n 30
DATA_DIR=processed_gray $PY -m src.clf.train --mode ft --seed 1 --n 30
echo "=== MODEL ABLATION ==="
$PY -m src.clf.train --mode ft --model resnet34 --seed 0
$PY -m src.clf.train --mode ft --model resnet50 --seed 0
$PY -m src.clf.train --mode ft --model vit_small_patch16_224 --seed 0
echo "=== NOAUG ==="
$PY -m src.clf.train --mode ft --seed 0 --noaug
$PY -m src.clf.train --mode ft --seed 1 --noaug
echo "=== 5-FOLD CV ==="
$PY -m src.clf.crossval
echo "NIGHT3 DONE"
} >> runs/overnight3.log 2>&1
