#!/bin/bash
cd /Users/arina_1/PycharmProject/thermal2
PY=.venv/bin/python
# ждём конца кривой
while ! grep -q "CURVE DONE" runs/curve.log 2>/dev/null; do sleep 60; done
{
echo "=== FOURIER ===";        $PY -m src.classical.fourier
echo "=== GRAY DATASET ===";   $PY -m src.data.make_gray
echo "=== GRAY: probe ===";    DATA_DIR=processed_gray $PY -m src.clf.train --mode probe --seed 0
echo "=== GRAY: ft ===";       DATA_DIR=processed_gray $PY -m src.clf.train --mode ft --seed 0
echo "=== DENOISE SWEEP ===";  $PY -m src.classical.denoise
echo "=== DENOISED ft ===";    DATA_DIR=processed_denoised $PY -m src.clf.train --mode ft --seed 0
echo "=== MORPHO BASELINE ==="; $PY -m src.classical.morpho_baseline
echo "OVERNIGHT DONE"
} >> runs/overnight.log 2>&1
