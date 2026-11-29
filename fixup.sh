#!/bin/bash
cd /Users/arina_1/PycharmProject/thermal2
PY=.venv/bin/python
{
echo "=== FOURIER ===";        $PY -m src.classical.fourier
echo "=== DENOISE SWEEP ===";  $PY -m src.classical.denoise
echo "=== MORPHO BASELINE ==="; $PY -m src.classical.morpho_baseline
echo "FIXUP DONE"
} >> runs/fixup.log 2>&1
