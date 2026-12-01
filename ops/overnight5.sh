#!/bin/bash
cd /Users/arina_1/PycharmProject/thermal2
PY=.venv/bin/python
while ! grep -q "NIGHT4 DONE" runs/overnight4.log 2>/dev/null; do sleep 120; done
{
echo "=== EXTRA FIGURES ===";     $PY -m src.classical.figures_extra
echo "=== GRAY+DENOISE DATASET ==="; $PY -m src.data.make_graydenoise
echo "=== GRAYDEN ft ===";       DATA_DIR=processed_grayden $PY -m src.clf.train --mode ft --seed 0
echo "=== GRAYDEN probe ===";    DATA_DIR=processed_grayden $PY -m src.clf.train --mode probe --seed 0
echo "=== PL 0.7 extra seeds ==="
DATA_DIR=pl_full_0.7 $PY -m src.clf.train --mode ft --seed 1
DATA_DIR=pl_full_0.7 $PY -m src.clf.train --mode ft --seed 2
echo "=== GRAY ft n=150 ===";    DATA_DIR=processed_gray $PY -m src.clf.train --mode ft --seed 0 --n 150
echo "=== DENOISED more ==="
DATA_DIR=processed_denoised $PY -m src.clf.train --mode ft --seed 1 --n 30
DATA_DIR=processed_denoised $PY -m src.clf.train --mode probe --seed 1
echo "=== MORE ARCH ==="
$PY -m src.clf.train --mode ft --model mobilenetv3_small_100 --seed 0
$PY -m src.clf.train --mode ft --model efficientnet_b0 --seed 0
echo "=== AGGREGATE FINAL ===";  $PY -m src.eval.aggregate
echo "NIGHT5 DONE"
} >> runs/overnight5.log 2>&1
