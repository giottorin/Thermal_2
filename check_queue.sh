#!/bin/bash
# Morning health check: what is done, what failed, what is still missing.
cd /Users/arina_1/PycharmProject/thermal2
echo "=== artifacts: $(ls runs/*processed_v2*.json 2>/dev/null | wc -l | tr -d ' ') v2 JSON files ==="
echo "=== failed runs ==="
cat runs/failed_v2.txt 2>/dev/null || echo "(no failures recorded)"
echo "=== expected-but-missing train runs ==="
for s in 0 1 2 3; do for m in probe ft; do for n in 30 75 150 300 all; do
  t="processed_v2_${m}_resnet18_s${s}_n${n}"
  [ -f "runs/${t}.json" ] || echo "MISSING $t"
done; done; done
for a in processed_v2_ft_resnet34_s0_nall processed_v2_ft_resnet50_s0_nall \
         processed_v2_ft_vit_small_patch16_224_s0_nall processed_v2_ft_convnext_tiny_s0_nall \
         processed_v2_ft_mobilenetv3_small_100_s0_nall processed_v2_ft_efficientnet_b0_s0_nall \
         processed_v2_gray_ft_resnet18_s0_nall processed_v2_grayden_ft_resnet18_s0_nall \
         processed_v2_ft_resnet18_s0_nall_noaug processed_v2_ft_resnet18_s1_nall_noaug \
         processed_v2_denoised_ft_resnet18_s0_n75 processed_v2_denoised_ft_resnet18_s1_n75 \
         cv_v2.json ood_eval_processed_v2.json; do
  [ -f "runs/$a" ] || [ -f "runs/${a%.json}.json" ] || echo "MISSING $a"
done
echo "=== tail of queue log ==="
tail -5 runs/mega_v2.log
