#!/bin/bash
cd /Users/arina_1/PycharmProject/thermal2
PY=.venv/bin/python
while ! grep -q "NIGHT5 DONE" runs/overnight5.log 2>/dev/null; do sleep 120; done
{
echo "=== SEEDS 3-4: color curve ==="
for s in 3 4; do
  $PY -m src.clf.train --mode probe --seed $s --n 30
  $PY -m src.clf.train --mode probe --seed $s --n 75
  $PY -m src.clf.train --mode probe --seed $s --n 150
  $PY -m src.clf.train --mode probe --seed $s
  $PY -m src.clf.train --mode ft --seed $s --n 30
  $PY -m src.clf.train --mode ft --seed $s --n 75
  $PY -m src.clf.train --mode ft --seed $s --n 150
  $PY -m src.clf.train --mode ft --seed $s
done
echo "=== GRAY ft seeds 1-2 (nall, n75) ==="
for s in 1 2; do
  DATA_DIR=processed_gray $PY -m src.clf.train --mode ft --seed $s
  DATA_DIR=processed_gray $PY -m src.clf.train --mode ft --seed $s --n 75
done
echo "=== MODERN ARCH (thesis lineage) ==="
$PY -m src.clf.train --mode ft --model convnext_tiny --seed 0
echo "=== YOLO11-cls (YOLOv3 successor) ==="
.venv/bin/yolo classify train data=data/processed model=yolo11n-cls.pt epochs=15 imgsz=224 device=cpu project=runs/yolo name=y11_ft || echo "yolo train failed"
.venv/bin/yolo classify val model=runs/yolo/y11_ft/weights/best.pt data=data/processed split=test || echo "yolo val failed"
echo "=== AGGREGATE ==="; $PY -m src.eval.aggregate
echo "NIGHT6 DONE"
} >> runs/overnight6.log 2>&1
