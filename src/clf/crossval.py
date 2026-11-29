"""Stratified, GROUP-AWARE 5-fold CV on train+val for ft ResNet18.

Groups = phash near-duplicate clusters (dist<=5) computed on the files
themselves — a whole group always lands in ONE fold (no leakage, same
principle as the split audit). Folds are dealt round-robin per class
so each fold stays roughly stratified.
"""
import os, random, json
import numpy as np, imagehash
from pathlib import Path
from PIL import Image
from src.clf import train as T

ROOT = Path("/Users/arina_1/PycharmProject/thermal2")
DATA_DIR = os.environ.get("DATA_DIR", "processed")
SRC = ROOT/"data"/DATA_DIR
random.seed(42)

OUT = ROOT/f"runs/cv_{DATA_DIR}.json"
if OUT.exists():
    print(f"skip crossval: {OUT} exists"); raise SystemExit(0)

files = sorted(list((SRC/"train").rglob("*.jpg")) + list((SRC/"val").rglob("*.jpg")))

# --- group files by phash near-duplicates (union-find, dist<=5) ---
H = np.array([int(str(imagehash.phash(Image.open(p))), 16) for p in files])
par = list(range(len(files)))
def find(x):
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
for i in range(len(files)):
    for j in range(i+1, len(files)):
        if (H[i] ^ H[j]).bit_count() <= 5:
            a, b = find(i), find(j)
            if a != b: par[a] = b
groups = {}
for i, p in enumerate(files):
    groups.setdefault(find(i), []).append(p)

# --- assign whole groups to folds, stratified by class ---
by_class_groups = {}
for g in groups.values():
    cls = g[0].parent.name
    by_class_groups.setdefault(cls, []).append(g)
folds = [[] for _ in range(5)]
for c, gs in by_class_groups.items():
    random.shuffle(gs)
    for i, g in enumerate(gs): folds[i % 5].extend(g)

res = []
for i in range(5):
    d = ROOT/f"data/cv_{DATA_DIR}_{i}"      # per-dataset dirs: no cross-contamination
    if d.exists():
        import shutil; shutil.rmtree(d)
    valset = set(folds[i])
    for s in ["train", "val"]:
        for p in files:
            if (s == "val") != (p in valset): continue
            dd = d/s/p.parent.name; dd.mkdir(parents=True, exist_ok=True)
            os.symlink(p.resolve(), dd/p.name)
    os.symlink((SRC/"test").resolve(), d/"test")
    broken = [p for p in d.rglob("*.jpg") if not p.exists()]
    assert not broken, f"fold{i}: {len(broken)} broken symlinks, e.g. {broken[0]}"
    T.DATA = d
    r, _ = T.run("ft", 0)
    res.append(r["macroF1"]); print(f"fold{i}: {r['macroF1']:.3f}")

print(f"CV macroF1: mean={np.mean(res):.3f} std={np.std(res):.3f}  "
      f"({len(groups)} groups kept whole)")
Path(ROOT/f"runs/cv_{DATA_DIR}.json").write_text(json.dumps(
    {"folds": res, "mean": float(np.mean(res)), "std": float(np.std(res)),
     "n_groups": len(groups), "group_aware": True, "dataset": DATA_DIR}))
