# thermal2 — Object Recognition in Thermal-Imager Data

[![tests](https://github.com/giottorin/Thermal_2/actions/workflows/tests.yml/badge.svg)](https://github.com/giottorin/Thermal_2/actions/workflows/tests.yml)
[![Dataset DOI](https://img.shields.io/badge/dataset-10.5281%2Fzenodo.24710055-blue)](https://doi.org/10.5281/zenodo.24710055)

Independent research project extending a 2022 BSc thesis on ML methods for
object recognition in thermal images. Classification + detection on a
self-collected, self-annotated dataset with an emphasis on **evaluation
hygiene**: duplicate audits on the final representation, session-aware
splits, seed-level uncertainty, and manual from-scratch reimplementation
of every mathematical method used.

## Dataset (v2s)

- 602 frames, 17 household/urban classes, ~1.24 objects/frame
- UI overlay cropped, phash near-duplicate audit on the cropped frames
- **Session-aware split** (423 train / 61 val / 118 test): frames from one
  shooting session never cross splits — measures generalization to unseen
  capture context, not memorization
- 159 OOD frames in 7 unknown groups for out-of-distribution evaluation
- 745 hand-annotated bounding boxes (makesense.ai), COCO + YOLO formats

## Key results (session-aware test, macroF1 mean±std over seeds)

| Model | macroF1 |
|---|---|
| EfficientNet-B0 (ft, 4 seeds) | **0.413 ± 0.049** |
| ResNet18 gray (ft, 4 seeds) | 0.396 ± 0.061 |
| ResNet18 color (ft, 4 seeds) | 0.337 ± 0.142 |
| Manual softmax probe (frozen features) | 0.344 |
| Morphology+HOG+kNN classical | 0.087 |
| Chance (17 classes) | 0.059 |

- 5-fold group-aware CV (ResNet18): **0.425 ± 0.089**
- OOD: in-distribution mean softmax confidence 0.52 vs 0.23–0.34 on unknown
  groups — the model is honestly uncertain on foreign objects
- YOLO11n-cls: test acc 0.653, top5 0.873 (single run)
- YOLO11n-detect: see `report/` for mAP after annotation pipeline completed

The v1→v2→v2s progression is itself a result: random splits measured
session memorization; the strict split quantifies the true cost of
cross-session domain shift. Findings: representation (gray) matters more
than architecture; the binding constraint is session diversity, not model
choice; high seed variance is a property of the task.

## Layout

```
src/clf/        training, crossval, pseudo-labeling (torch/timm)
src/manual/     from-scratch math: metrics, softmax/CE, kNN/k-means/Otsu,
                morphology/HOG, gradient descent, bootstrap, McNemar
src/classical/  morphology baseline, Fourier analysis, wavelet denoise,
                Newton-cooling fit, Grad-CAM
src/data/       manifest, split verification, annotation builders
src/eval/       aggregation, OOD evaluation
report/         draft_report.md, manual_math.md, results_summary.md
data/           dataset (published separately on Zenodo/Kaggle — see below)
```

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
DATA_DIR=processed_v2s python -m src.clf.train --mode ft --seed 0 --model resnet18
python -m src.eval.aggregate          # rebuild report/results_summary.md
python -m src.manual.check_all        # validate manual implementations
```

For the manual-math checks alone a lightweight install is enough
(`numpy scipy scikit-learn scikit-image pillow torch` — the same set CI uses);
training the neural baselines needs the full `requirements.txt`.

Experiment-queue scripts live in `ops/` (`mega_v2s.sh`, `night_v2s.sh`,
`overnight*.sh`) — they are the exact commands that produced the reported runs,
idempotent: completed runs are skipped via their JSON artifacts.

`notebooks/thermal2-eda-and-baseline.ipynb` — executable EDA of the dataset
with a classical HOG baseline (runs on Kaggle out of the box against the
dataset mirror).

## License & citation

Code: MIT. Dataset: CC-BY-4.0 — [doi.org/10.5281/zenodo.24710055](https://doi.org/10.5281/zenodo.24710055) (also on [Kaggle](https://www.kaggle.com/datasets/arinaabrosimova/thermal-imager-household-objects)).

```
Abrosimova, A. (2026). Thermal-Imager Household Objects:
  session-aware dataset and benchmark (1.0) [Dataset].
  Zenodo. https://doi.org/10.5281/zenodo.24710055
```

Reports in `report/` document methodology, incidents, and limitations.
