"""Baseline: ResNet18 fine-tune vs linear probe on thermal dataset."""
import json, argparse, random
import numpy as np, torch, timm
from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

ROOT = Path("/Users/arina_1/PycharmProject/thermal2")
DATA_DIR = __import__("os").environ.get("DATA_DIR","processed")
DATA = ROOT / "data" / DATA_DIR

def run(mode, seed, epochs=30, n_sub=None, model_name='resnet18', aug=True):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if aug:
        tf = transforms.Compose([
            transforms.Resize(256), transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(), transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    else:
        tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
            transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    tv = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
        transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    tr = datasets.ImageFolder(DATA/"train", tf)
    n_classes = len(tr.classes)
    if n_sub:  # stratified subsample to n_sub images
        idx_by_c = {}
        for i,(_,c) in enumerate(tr.samples): idx_by_c.setdefault(c,[]).append(i)
        idx = [i for c,ids in sorted(idx_by_c.items()) for i in random.sample(ids, max(1,round(n_sub*len(ids)/len(tr.samples))))]
        tr = torch.utils.data.Subset(tr, idx)
    va = datasets.ImageFolder(DATA/"val", tv); te = datasets.ImageFolder(DATA/"test", tv)
    dl = lambda ds,sh: DataLoader(ds, batch_size=32, shuffle=sh, num_workers=0)
    model = timm.create_model(model_name, pretrained=True, num_classes=n_classes)
    if mode == "probe":
        for n,p in model.named_parameters():
            if 'fc' not in n: p.requires_grad = False
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4)
    lossf = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    best_f1, best_state = 0, None
    for ep in range(epochs):
        model.train()
        for x,y in dl(tr,True):
            opt.zero_grad(); lossf(model(x),y).backward(); opt.step()
        if (ep+1)%5==0 or ep==epochs-1:
            f1 = evaluate(model, dl(va,False))[1]
            if f1 > best_f1: best_f1, best_state = f1, {k:v.clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    acc, f1, cm, per_class = evaluate(model, dl(te,False), cm=True)
    print(f"mode={mode} model={model_name} aug={aug} seed={seed} n={n_sub or 'all'} -> test acc={acc:.3f} macroF1={f1:.3f}")
    return {"mode":mode,"model":model_name,"aug":aug,"seed":seed,"n":n_sub,"acc":acc,"macroF1":f1,
            "per_class":per_class,"cm":cm.tolist()}, model

def evaluate(model, loader, cm=False):
    model.eval(); yt,yp=[],[]
    with torch.no_grad():
        for x,y in loader:
            yt+=y.tolist(); yp+=model(x).argmax(1).tolist()
    acc=accuracy_score(yt,yp); f1=f1_score(yt,yp,average='macro',zero_division=0)
    if cm:
        return acc,f1,confusion_matrix(yt,yp),f1_score(yt,yp,average=None,zero_division=0).round(3).tolist()
    return acc,f1

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="ft", choices=["ft","probe"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--noaug", action="store_true")
    a = ap.parse_args()
    r, m = run(a.mode, a.seed, n_sub=a.n, model_name=a.model, aug=not a.noaug)
    tag=f"{DATA_DIR}_{a.mode}_{a.model}_s{a.seed}_n{a.n or 'all'}" + ("_noaug" if a.noaug else "")
    Path(ROOT/f"runs/{tag}.json").write_text(json.dumps(r))
    if a.save: torch.save(m.state_dict(), ROOT/f"runs/ckpt_{tag}.pt")
