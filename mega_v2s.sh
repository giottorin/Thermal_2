#!/bin/bash
# Resumable v2 queue: skips any run whose JSON artifact already exists.
cd /Users/arina_1/PycharmProject/thermal2
PY=.venv/bin/python
V2=processed_v2s

run_missing () {  # $1=DATA_DIR $2=mode $3=seed $4=n $5=model $6=extra flags
  local tag="$1_$2_$5_s$3_n$4"
  [ "$6" = "noaug" ] && tag="${tag}_noaug"
  if [ -f "runs/${tag}.json" ]; then echo "skip $tag"; return 0; fi
  local args="--mode $2 --seed $3 --model $5"
  [ "$4" != "all" ] && args="$args --n $4"
  [ "$6" = "noaug" ] && args="$args --noaug"
  [ "$6" = "save"  ] && args="$args --save"
  echo ">>> $tag"
  if ! DATA_DIR=$1 $PY -m src.clf.train $args; then
    echo "FAILED $tag" | tee -a runs/failed_v2s.txt
  fi
}

{
echo "=== V2 CORE CURVE ==="
for s in 0 1 2 3; do
  for m in probe ft; do
    for n in 30 75 150 300 all; do
      EX=""
      if [ "$m" = ft ] && [ "$s" = 0 ] && [ "$n" = all ]; then EX="save"; fi
      run_missing $V2 $m $s $n resnet18 $EX
    done
  done
done
echo "=== V2 GRAY/DENOISED ==="
for s in 0 1 2; do run_missing processed_v2s_gray ft $s all resnet18; done
run_missing processed_v2s_gray probe 0 all resnet18
for s in 0 1; do run_missing processed_v2s_denoised ft $s 75 resnet18; done
run_missing processed_v2s_grayden ft 0 all resnet18
echo "=== V2 ARCHS ==="
for mdl in resnet34 resnet50 vit_small_patch16_224 convnext_tiny mobilenetv3_small_100 efficientnet_b0; do
  run_missing $V2 ft 0 all $mdl
done
echo "=== V2 NOAUG ==="
run_missing $V2 ft 0 all resnet18 noaug
run_missing $V2 ft 1 all resnet18 noaug
echo "=== V2 CV ==="
DATA_DIR=$V2 $PY -m src.clf.crossval      || echo "FAILED crossval"      | tee -a runs/failed_v2s.txt
echo "=== V2 CLASSICS ==="
DATA_DIR=$V2 $PY -m src.classical.fourier && cp report/figures/fourier_radial.png report/figures/fourier_radial_v2s.png \
                                          || echo "FAILED fourier"       | tee -a runs/failed_v2s.txt
DATA_DIR=$V2 $PY -m src.classical.morpho_baseline \
                                          || echo "FAILED morpho"        | tee -a runs/failed_v2s.txt
echo "=== V2 PSEUDOLABEL ==="
DATA_DIR=$V2 $PY -m src.clf.pseudolabel   || echo "FAILED pseudolabel"   | tee -a runs/failed_v2s.txt
echo "=== V2 GRADCAM + OOD ==="
DATA_DIR=$V2 $PY -m src.classical.gradcam || echo "FAILED gradcam"       | tee -a runs/failed_v2s.txt
DATA_DIR=$V2 $PY -m src.eval.ood          || echo "FAILED ood"           | tee -a runs/failed_v2s.txt
echo "=== V2 YOLO11 ==="
.venv/bin/yolo classify train data=data/processed_v2s model=yolo11n-cls.pt epochs=15 imgsz=224 device=cpu project=runs/yolo name=y11_v2s || echo "yolo failed"
.venv/bin/yolo classify val model=runs/yolo/y11_v2s/weights/best.pt data=data/processed_v2s split=test || true
echo "=== AGGREGATE ==="; $PY -m src.eval.aggregate
echo "MEGA_V2S DONE"
} >> runs/mega_v2s.log 2>&1
