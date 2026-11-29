#!/bin/bash
cd /Users/arina_1/PycharmProject/thermal2
PY=.venv/bin/python
{
echo "=== DENOISED rerun ==="
DATA_DIR=processed_denoised $PY -m src.clf.train --mode ft --seed 0 --n 75
DATA_DIR=processed_denoised $PY -m src.clf.train --mode ft --seed 1 --n 75
DATA_DIR=processed_denoised $PY -m src.clf.train --mode ft --seed 0 --n 30
echo "=== GRADCAM ==="
$PY -m src.classical.gradcam
echo "FIXUP3 DONE"
} >> runs/fixup3.log 2>&1
