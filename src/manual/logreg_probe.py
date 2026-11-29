"""Manual linear probe: extract frozen ResNet18 features once, then train
multiclass logistic regression by hand-written gradient descent
(src/manual/optimize.softmax_regression_gd). Same estimator as train.py
mode=probe (last layer on frozen features) but with the whole learning
loop visible -- this is the 'optimization' course applied to the real data.

Writes runs/{DATA_DIR}_logreg_manual.json to compare with probe runs.
"""
import json, os, sys
import numpy as np
import torch, timm
from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.manual.optimize import softmax_regression_gd
from src.manual.metrics import confusion_matrix, macro_f1

ROOT = Path("/Users/arina_1/PycharmProject/thermal2")
DATA_DIR = os.environ.get("DATA_DIR", "processed_v2s")
DATA = ROOT / "data" / DATA_DIR


def features(model, split, tv):
    ds = datasets.ImageFolder(DATA / split, tv)
    X, y = [], []
    with torch.no_grad():
        for x, yy in DataLoader(ds, batch_size=64):
            X.append(model.forward_features(x).mean((2, 3)).numpy())  # GAP -> 512-d
            y.append(yy.numpy())
    return np.concatenate(X), np.concatenate(y), ds.classes


def main():
    tv = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
        transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    model = timm.create_model("resnet18", pretrained=True, num_classes=0)
    model.eval()
    Xtr, ytr, classes = features(model, "train", tv)
    Xte, yte, _ = features(model, "test", tv)
    # standardise features (per-dim mean/std of TRAIN only -- statistics!)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    W, b, trace = softmax_regression_gd(Xtr, ytr, len(classes),
                                        lr=0.5, epochs=1500, l2=1e-4)
    pred = (Xte @ W + b).argmax(1)
    cm = confusion_matrix(yte, pred, len(classes))
    acc = float((pred == yte).mean()); f1 = macro_f1(cm)
    out = {"dataset": DATA_DIR, "mode": "probe_manual", "model": "resnet18",
           "method": "manual softmax-regression GD on "
           "frozen resnet18 features (512-d, standardized)", "acc": acc,
           "macroF1": f1, "cm": cm.tolist(), "loss_trace": trace,
           "note": "no Adam, no autograd: W -= lr * X^T(P-Y)/n, full batch"}
    Path(ROOT / f"runs/{DATA_DIR}_logreg_manual.json").write_text(json.dumps(out))
    print(f"manual logreg probe: acc={acc:.3f} macroF1={f1:.3f} "
          f"(loss {trace[0]:.3f} -> {trace[-1]:.3f})")


if __name__ == "__main__":
    main()
