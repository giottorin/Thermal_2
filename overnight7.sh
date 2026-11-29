#!/bin/bash
cd /Users/arina_1/PycharmProject/thermal2
PY=.venv/bin/python
while ! grep -q "NIGHT6 DONE" runs/overnight6.log 2>/dev/null; do sleep 120; done
{
echo "=== V2 (17 classes) ==="
DATA_DIR=processed_v2 $PY -m src.clf.train --mode probe --seed 0
DATA_DIR=processed_v2 $PY -m src.clf.train --mode probe --seed 1
for s in 0 1 2; do DATA_DIR=processed_v2 $PY -m src.clf.train --mode ft --seed $s; done
echo "=== V2 gray ==="
$PY - <<'PY'
import numpy as np
from PIL import Image
from pathlib import Path
SRC=Path("data/processed_v2"); DST=Path("data/processed_v2_gray")
for p in SRC.rglob("*.jpg"):
    out=DST/p.relative_to(SRC); out.parent.mkdir(parents=True,exist_ok=True)
    Image.open(p).convert('L').convert('RGB').save(out)
print("v2_gray:",len(list(DST.rglob("*.jpg"))))
PY
DATA_DIR=processed_v2_gray $PY -m src.clf.train --mode ft --seed 0
echo "=== AGGREGATE ==="; $PY -m src.eval.aggregate
echo "NIGHT7 DONE"
} >> runs/overnight7.log 2>&1
