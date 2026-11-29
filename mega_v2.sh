#!/bin/bash
cd /Users/arina_1/PycharmProject/thermal2
PY=.venv/bin/python
V2=processed_v2
while ! grep -q "NIGHT5 DONE" runs/overnight5.log 2>/dev/null; do sleep 60; done
cp report/figures/fourier_radial.png report/figures/fourier_radial_v1.png 2>/dev/null
{
echo "=== V2 DATASETS: gray / denoised / grayden ==="
$PY - <<'PY'
import numpy as np, pywt
from PIL import Image
from pathlib import Path
SRC=Path("data/processed_v2")
def wden(a):
    c=pywt.wavedec2(a,'db4',level=3)
    s=np.median(np.abs(c[-1][0]))/0.6745; t=s*np.sqrt(2*np.log(a.size))
    n=[c[0]]+[tuple(pywt.threshold(d,t,'soft') for d in det) for det in c[1:]]
    r=pywt.waverec2(n,'db4'); o=np.zeros_like(a)
    h,w=min(a.shape[0],r.shape[0]),min(a.shape[1],r.shape[1]); o[:h,:w]=r[:h,:w]
    return np.clip(o,0,1)
for suffix,fn in {"gray":lambda a:a, "denoised":wden, "grayden":wden}.items():
    DST=Path(f"data/processed_v2_{suffix}")
    for p in SRC.rglob("*.jpg"):
        out=DST/p.relative_to(SRC); out.parent.mkdir(parents=True,exist_ok=True)
        a=np.asarray(Image.open(p).convert('L'),float)/255.
        Image.fromarray((fn(a)*255).astype('uint8')).convert('RGB').save(out)
    print(suffix,len(list(DST.rglob("*.jpg"))))
PY
echo "=== V2 CORE CURVE probe+ft x {30,75,150,300,all} x seeds 0-3 ==="
for s in 0 1 2 3; do
  for m in probe ft; do
    for n in 30 75 150 300 all; do
      EXTRA=""
      if [ "$m" = ft ] && [ "$s" = 0 ] && [ "$n" = all ]; then EXTRA="--save"; fi
      if [ "$n" = all ]; then
        DATA_DIR=$V2 $PY -m src.clf.train --mode $m --seed $s $EXTRA
      else
        DATA_DIR=$V2 $PY -m src.clf.train --mode $m --seed $s --n $n
      fi
    done
  done
done
echo "=== V2 GRAY/DENOISED ==="
for s in 0 1 2; do DATA_DIR=processed_v2_gray $PY -m src.clf.train --mode ft --seed $s; done
DATA_DIR=processed_v2_gray $PY -m src.clf.train --mode probe --seed 0
for s in 0 1; do DATA_DIR=processed_v2_denoised $PY -m src.clf.train --mode ft --seed $s --n 75; done
DATA_DIR=processed_v2_grayden $PY -m src.clf.train --mode ft --seed 0
echo "=== V2 ARCHS ==="
for mdl in resnet34 resnet50 vit_small_patch16_224 convnext_tiny mobilenetv3_small_100 efficientnet_b0; do
  DATA_DIR=$V2 $PY -m src.clf.train --mode ft --model $mdl --seed 0
done
echo "=== V2 NOAUG ==="
DATA_DIR=$V2 $PY -m src.clf.train --mode ft --seed 0 --noaug
DATA_DIR=$V2 $PY -m src.clf.train --mode ft --seed 1 --noaug
echo "=== V2 CV ==="
DATA_DIR=$V2 $PY -m src.clf.crossval
echo "=== V2 CLASSICS ==="
DATA_DIR=$V2 $PY -m src.classical.fourier && cp report/figures/fourier_radial.png report/figures/fourier_radial_v2.png
DATA_DIR=$V2 $PY -m src.classical.morpho_baseline
echo "=== V2 PSEUDOLABEL ==="
DATA_DIR=$V2 $PY -m src.clf.pseudolabel
echo "=== V2 GRADCAM + OOD ==="
DATA_DIR=$V2 $PY -m src.classical.gradcam
DATA_DIR=$V2 $PY -m src.eval.ood
echo "=== V2 YOLO11 ==="
.venv/bin/yolo classify train data=data/processed_v2 model=yolo11n-cls.pt epochs=15 imgsz=224 device=cpu project=runs/yolo name=y11_v2 || echo "yolo failed"
.venv/bin/yolo classify val model=runs/yolo/y11_v2/weights/best.pt data=data/processed_v2 split=test || true
echo "=== AGGREGATE ==="; $PY -m src.eval.aggregate
echo "MEGA_V2 DONE"
} >> runs/mega_v2.log 2>&1
