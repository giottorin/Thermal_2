#!/bin/bash
cd /Users/arina_1/PycharmProject/thermal2
PY=.venv/bin/python
{
echo "=== FOURIER ===";   $PY -m src.classical.fourier
echo "=== DENOISE ===";   $PY -m src.classical.denoise
echo "=== GRADCAM ===";   $PY -m src.classical.gradcam
echo "FIXUP2 DONE"
} >> runs/fixup2.log 2>&1
