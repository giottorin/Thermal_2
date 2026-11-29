"""Classical pipeline baseline: top-hat -> Otsu -> largest blob -> HOG kNN."""
import numpy as np
from pathlib import Path
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.feature import hog
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score, accuracy_score

def tophat(img, k=25):
    return img - ndi.maximum_filter(ndi.minimum_filter(img, k), k)
def feat(p):
    a = np.asarray(Image.open(p).convert('L').resize((128,160)), float)/255.
    th = tophat(a)
    try:
        mask = th > threshold_otsu(th)
    except Exception:
        mask = np.zeros_like(th, bool)
    lab, n = ndi.label(mask)
    if n:
        sizes = ndi.sum(mask, lab, range(1,n+1))
        blob = lab == (1+np.argmax(sizes))
        ys, xs = np.where(blob)
        if len(ys):
            y0,y1,x0,x1 = ys.min(),ys.max()+1,xs.min(),xs.max()+1
            crop = a[y0:y1,x0:x1]
            if crop.size: a = np.asarray(Image.fromarray((crop*255).astype('uint8')).resize((128,160)),float)/255.
    return hog(a, pixels_per_cell=(16,16), cells_per_block=(2,2))

def load(split):
    X,y=[],[]
    for d in sorted(Path(f"data/{__import__('os').environ.get('DATA_DIR','processed')}/{split}").iterdir()):
        if d.is_dir():
            for p in d.glob("*.jpg"): X.append(feat(p)); y.append(d.name)
    return np.array(X), np.array(y)
Xtr,ytr = load("train"); Xte,yte = load("test")
knn = KNeighborsClassifier(3).fit(Xtr,ytr)
pred = knn.predict(Xte)
print("morpho+HOG+kNN: acc=%.3f macroF1=%.3f" % (accuracy_score(yte,pred), f1_score(yte,pred,average='macro')))
