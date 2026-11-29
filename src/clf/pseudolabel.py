"""Self-training under label scarcity: train on 20% labels, pseudo-label rest, retrain."""
import os, random, json, shutil
import numpy as np, torch
from pathlib import Path
from torchvision import datasets, transforms
from src.clf import train as T

ROOT = Path("/Users/arina_1/PycharmProject/thermal2")
DATA_DIR = os.environ.get("DATA_DIR", "processed")
SRC = ROOT/"data"/DATA_DIR
random.seed(0); np.random.seed(0); torch.manual_seed(0)

def fresh_dir(p):
    if p.exists() or p.is_symlink(): shutil.rmtree(p)
    p.mkdir(parents=True)
    return p

# 1) stratified 20% labeled subset + flat pool of unlabeled files
def build(frac=0.2):
    lab = fresh_dir(ROOT/f"data/pl_labeled_{DATA_DIR}")
    unl = fresh_dir(ROOT/f"data/pl_unlabeled_{DATA_DIR}")
    for split in ["val", "test"]:
        os.symlink((SRC/split).resolve(), lab/split)
    files = sorted((SRC/"train").rglob("*.jpg"))
    by = {}
    for p in files: by.setdefault(p.parent.name, []).append(p)
    chosen = set()
    for c, ids in by.items(): chosen |= set(random.sample(ids, max(1, round(len(ids)*frac))))
    for p in files:
        if p in chosen:
            d = lab/"train"/p.parent.name
        else:
            d = unl/p.parent.name   # папки чисто для ориентации; метки не используем
        d.mkdir(parents=True, exist_ok=True)
        os.symlink(p.resolve(), d/p.name)
    return lab, sorted(unl.rglob("*.jpg")), len(chosen)

def predict(model, files):
    tv = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
        transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    model.eval(); out = []
    classes = datasets.ImageFolder(str(SRC/"train")).classes
    from PIL import Image
    with torch.no_grad():
        for p in files:
            x = tv(Image.open(p)).unsqueeze(0)
            prob = model(x).softmax(1).squeeze(0)
            c, i = prob.max(0)
            out.append((p, classes[int(i)], float(c)))
    return out

if __name__ == "__main__":
    lab, unl_files, nlab = build()
    print(f"labeled={nlab} unlabeled={len(unl_files)}")
    T.DATA = lab
    r0, m0 = T.run("ft", 0)                       # модель на 20% меток
    print("base(20% labels):", r0["macroF1"])
    preds = predict(m0, unl_files)
    for thr in [0.5, 0.7, 0.9]:
        full = fresh_dir(ROOT/f"data/pl_full_{DATA_DIR}_{thr}")
        for split in ["val", "test"]:
            os.symlink((SRC/split).resolve(), full/split)
        for p in (lab/"train").rglob("*.jpg"):
            d = full/"train"/p.parent.name; d.mkdir(parents=True, exist_ok=True)
            os.symlink(p.resolve(), d/p.name)
        kept = [(p, c) for p, c, pr in preds if pr >= thr]
        for p, c in kept:
            d = full/"train"/c; d.mkdir(parents=True, exist_ok=True)
            os.symlink(p.resolve(), d/p.name)
        T.DATA = full
        r, _ = T.run("ft", 0)
        print(f"thr={thr} pseudo_kept={len(kept)} -> macroF1={r['macroF1']:.3f}")
        Path(ROOT/f"runs/pl_{DATA_DIR}_{thr}.json").write_text(json.dumps(
            {"thr": thr, "kept": len(kept), "base20": r0["macroF1"], **r}))
