"""Stage Zenodo + Kaggle deposits under publish/build/.

  publish/build/zenodo/thermal2_dataset_v2s.zip   dataset + annotations + notes
  publish/build/zenodo/thermal2_results.zip       runs/*.json + summaries
  publish/build/kaggle/                           Kaggle dataset dir (+ metadata)

Upload manually: zenodo.org (new upload), kaggle.com (new dataset) or
`kaggle datasets create -p publish/build/kaggle`.
"""
import json, shutil, zipfile
from pathlib import Path

ROOT = Path("/Users/arina_1/PycharmProject/thermal2")
BUILD = ROOT / "publish/build"
ZEN, KAG = BUILD / "zenodo", BUILD / "kaggle"
for d in [ZEN, KAG]:
    d.mkdir(parents=True, exist_ok=True)

def zipdir(out, items, skip=()):
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for base, arc in items:
            base = ROOT / base
            for p in sorted(base.rglob("*")):
                if p.is_file() and not any(p.match(s) for s in skip):
                    z.write(p, arc / p.relative_to(base))
    print(out.name, f"{out.stat().st_size/1e6:.1f} MB")

# --- Zenodo dataset zip ---
zipdir(ZEN / "thermal2_dataset_v2s.zip", [
    ("data/processed_v2s", Path("images")),
    ("data/annotations_processed_v2s", Path("annotations")),
    ("data/ood", Path("ood")),
    ("data/dataset_notes.md", Path(".")),
    ("report/dataset_notes.md", Path(".")),
])
# --- Zenodo results compendium ---
zipdir(ZEN / "thermal2_results.zip", [
    ("report", Path("report")),
    ("runs", Path("runs")),
], skip=("*.pt", "*.ckpt", "*.mp4"))
shutil.copy(ROOT / "LICENSE", ZEN / "LICENSE_code.txt")
print("zenodo staged")

# --- Kaggle: images + labels in dataset layout ---
kimg, klab = KAG / "images", KAG / "labels"
for s in ["train", "val", "test"]:
    (kimg / s).mkdir(parents=True, exist_ok=True)
    (klab / s).mkdir(parents=True, exist_ok=True)
    for p in (ROOT / "data/yolo_v2s/images" / s).glob("*.jpg"):
        d = kimg / s / p.name
        if not d.exists():
            d.symlink_to(p.resolve())
    for p in (ROOT / "data/yolo_v2s/labels" / s).glob("*.txt"):
        shutil.copy(p, klab / s / p.name)
meta = {
    "title": "Thermal-Imager Household Objects (session-aware splits)",
    "id": "arina/thermal2-v2s",
    "licenses": [{"name": "CC-BY-4.0"}],
    "description": open(ROOT / "report/dataset_notes.md").read()
        if (ROOT / "report/dataset_notes.md").exists() else "",
}
(KAG / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
print("kaggle staged:", KAG)
