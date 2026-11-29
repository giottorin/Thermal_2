"""Grad-CAM (manual, no external deps) + confusion matrix + per-image predictions."""
import numpy as np, torch, timm, json, csv, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from torchvision import datasets, transforms
from sklearn.metrics import confusion_matrix

ROOT=Path("/Users/arina_1/PycharmProject/thermal2")
DATA_DIR=__import__('os').environ.get('DATA_DIR','processed')
tv=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),
    transforms.ToTensor(),transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
ds=datasets.ImageFolder(str(ROOT/f"data/{DATA_DIR}/test"), tv)
classes=ds.classes
model=timm.create_model('resnet18',pretrained=False,num_classes=len(classes))
model.load_state_dict(torch.load(ROOT/f"runs/ckpt_{DATA_DIR}_ft_resnet18_s0_nall.pt",map_location='cpu'))
model.eval()

rows=[]
with torch.no_grad():
    for s in ds.samples:
        x=tv(Image.open(s[0])); y=s[1]
        prob=model(x.unsqueeze(0)).softmax(1).squeeze(0)
        c,i=prob.max(0)
        rows.append({"file":str(Path(s[0]).relative_to(ROOT/f"data/{DATA_DIR}")),"true":classes[y],
                     "pred":classes[int(i)],"conf":round(float(c),3),"ok":bool(int(i)==y)})
with open(ROOT/f"runs/test_preds_{DATA_DIR}.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

yt=[r["true"] for r in rows]; yp=[r["pred"] for r in rows]
cm=confusion_matrix(yt,yp,labels=classes)
fig,ax=plt.subplots(figsize=(9,7))
im=ax.imshow(cm,cmap="Blues")
ax.set_xticks(range(len(classes)),classes,rotation=90); ax.set_yticks(range(len(classes)),classes)
for i in range(15):
    for j in range(15):
        if cm[i,j]: ax.text(j,i,cm[i,j],ha="center",va="center",fontsize=7)
ax.set_xlabel("pred"); ax.set_ylabel("true"); fig.colorbar(im)
plt.tight_layout(); plt.savefig(ROOT/f"report/figures/confusion_{DATA_DIR}.png",dpi=150)

# --- manual Grad-CAM on layer4[-1] ---
store={}
model.layer4[-1].register_forward_hook(lambda m,i,o: store.__setitem__('a',o.detach()))
model.layer4[-1].register_full_backward_hook(lambda m,gi,go: store.__setitem__('g',go[0].detach()))
def cam_mask(p):
    model.zero_grad()
    out=model(tv(Image.open(p)).unsqueeze(0))
    out[0,out.argmax(1)].backward()
    A,G=store['a'][0],store['g'][0]
    cam=torch.relu((G.mean(dim=(1,2))[:,None,None]*A).sum(0)).numpy()
    return (cam-cam.min())/(cam.max()-cam.min()+1e-9)
def overlay(p):
    img=np.asarray(Image.open(p).resize((224,224)).convert('RGB'),np.float32)/255.
    m=np.asarray(Image.fromarray((cam_mask(p)*255).astype('uint8')).resize((224,224)),np.float32)/255.
    hm=plt.get_cmap('jet')(m)[...,:3]
    return np.clip(0.55*img+0.45*hm,0,1)

wrong=[r for r in rows if not r["ok"]]
right=sorted([r for r in rows if r["ok"]],key=lambda r:-r["conf"])[:6]
def grid(items,fname):
    fig,axes=plt.subplots(2,3,figsize=(9,6))
    for ax,it in zip(axes.ravel(),items[:6]):
        ax.imshow(overlay(ROOT/f"data/{DATA_DIR}"/it["file"]))
        ax.set_title(f"{it['true']}→{it['pred']}",fontsize=8); ax.axis('off')
    for ax in axes.ravel()[len(items):]: ax.axis('off')
    plt.tight_layout(); plt.savefig(ROOT/f"report/figures/{fname}",dpi=150)
grid(wrong,f"gradcam_wrong_{DATA_DIR}.png"); grid(right,f"gradcam_right_{DATA_DIR}.png")
print(f"wrong={len(wrong)} saved confusion+gradcam+test_preds.csv")
