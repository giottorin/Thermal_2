#!/bin/bash
cd /Users/arina_1/PycharmProject/thermal2
PY=.venv/bin/python
while ! grep -q "OVERNIGHT DONE" runs/overnight.log 2>/dev/null; do sleep 60; done
{
echo "=== FT CKPT ===";          $PY -m src.clf.train --mode ft --seed 0 --save
echo "=== GRAY ft n=75 ===";     DATA_DIR=processed_gray $PY -m src.clf.train --mode ft --seed 0 --n 75
echo "=== DENOISED probe ===";   DATA_DIR=processed_denoised $PY -m src.clf.train --mode probe --seed 0
echo "=== PSEUDOLABELING ===";   $PY -m src.clf.pseudolabel
echo "=== GRADCAM+ERRORS ===";   $PY -m src.classical.gradcam
echo "NIGHT2 DONE"
} >> runs/overnight2.log 2>&1
