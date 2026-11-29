"""Open-set evaluation: trained classifier vs unseen classes.

Scans data/ood/*/ — each subfolder is one external OOD group.
Applies the same UI crop as dataset_cropped, then eval transforms.
Reports softmax confidence distribution + top predictions per OOD folder.
"""
import json, torch, timm
import numpy as np
from pathlib import Path
from PIL import Image
from torchvision import transforms, datasets

ROOT = Path("/Users/arina_1/PycharmProject/thermal2")
DATA_DIR = __import__('os').environ.get('DATA_DIR','processed')
OOD = ROOT/"data/ood"
FOLDERS = {d.name: d for d in sorted(OOD.iterdir()) if d.is_dir()}

tv = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

classes = datasets.ImageFolder(str(ROOT/f"data/{DATA_DIR}/train")).classes
model = timm.create_model('resnet18', pretrained=False, num_classes=len(classes))
model.load_state_dict(torch.load(ROOT/f"runs/ckpt_{DATA_DIR}_ft_resnet18_s0_nall.pt", map_location='cpu'))
model.eval()
FOLDERS = {k:v for k,v in FOLDERS.items() if k not in classes}  # in-domain classes are not OOD

def ui_crop(im):
    w, h = im.size
    return im.crop((int(w*0.04), int(h*0.12), int(w*0.94), int(h*0.88)))

# in-distribution baseline: max softmax on the real test set
te = datasets.ImageFolder(str(ROOT/f"data/{DATA_DIR}/test"), tv)
id_conf = []
with torch.no_grad():
    for x, _ in torch.utils.data.DataLoader(te, batch_size=32):
        id_conf += model(x).softmax(1).max(1).values.tolist()
print(f"in-distribution test: mean max-prob={np.mean(id_conf):.3f} median={np.median(id_conf):.3f}")

report = {"in_dist_mean_conf": float(np.mean(id_conf)), "classes": classes}
for name, folder in FOLDERS.items():
    probs, preds = [], {}
    for p in sorted(folder.glob("*.jpg")):
        im = ui_crop(Image.open(p).convert("RGB"))
        with torch.no_grad():
            pr = model(tv(im).unsqueeze(0)).softmax(1).squeeze(0)
        top = pr.argmax().item()
        preds[classes[top]] = preds.get(classes[top], 0) + 1
        probs.append(float(pr.max()))
    report[name] = {"n": len(probs), "mean_conf": float(np.mean(probs)),
                    "median_conf": float(np.median(probs)),
                    "frac_conf_gt_0.5": float(np.mean([c > 0.5 for c in probs])),
                    "top_predictions": preds}
    print(f"{name}: n={len(probs)} mean_conf={np.mean(probs):.3f} "
          f"frac>0.5={np.mean([c>0.5 for c in probs]):.2f} preds={preds}")

Path(ROOT/f"runs/ood_eval_{DATA_DIR}.json").write_text(json.dumps(report, indent=2))
print(f"saved runs/ood_eval_{DATA_DIR}.json")
