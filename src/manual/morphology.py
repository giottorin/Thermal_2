"""Image algorithms from scratch: grayscale morphology (separable min/max
filter), connected components (union-find), HOG descriptor.

Matches the pipeline pieces in classical/morpho_baseline.py:
  tophat = img - closing(img)      (black top-hat: removes dark structure,
  Otsu threshold, largest 4-connected blob, HOG(9 bins, 16px cells, 2x2
  blocks, L2-Hys clip 0.2).

Separable trick: a k x k max filter = row-wise 1 x k pass then column-wise
k x 1 pass. Cost O(n*k) instead of O(n*k^2); scipy's max_filter default
border mode 'reflect' is reproduced by edge-reflection padding.

skimage.hog specifics reproduced here: unsigned gradient (0..180 deg),
nearest orientation bin, no spatial interpolation, block stride 1 cell,
L2-Hys normalisation (L2, clip 0.2, renormalise).
"""
import numpy as np
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sliding_extreme_1d(a, k, fun):      # along last axis
    r = k // 2
    p = np.pad(a, [(0, 0)] * (a.ndim - 1) + [(r, r)], mode="reflect")
    win = np.lib.stride_tricks.sliding_window_view(p, k, axis=-1)
    return fun(win, axis=-1)

def max_filter(a, k=25): return _sliding_extreme_1d(_sliding_extreme_1d(a, k, np.max).T, k, np.max).T
def min_filter(a, k=25): return _sliding_extreme_1d(_sliding_extreme_1d(a, k, np.min).T, k, np.min).T

def closing(a, k=25):    return max_filter(min_filter(a, k), k)
def black_tophat(a, k=25): return a - closing(a, k)


def label4(mask):
    """4-connected components via union-find (same connectivity as
    scipy.ndimage.label default structure). Returns (labels, n)."""
    h, w = mask.shape
    lab = np.zeros((h, w), int)
    parent = [0]
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[max(ra, rb)] = min(ra, rb)
    for i in range(h):
        for j in range(w):
            if not mask[i, j]: continue
            up = lab[i-1, j] if i else 0
            left = lab[i, j-1] if j else 0
            if up and left:
                lab[i, j] = find(up); union(up, left)
            elif up or left:
                lab[i, j] = find(up or left)
            else:
                lab[i, j] = len(parent); parent.append(len(parent))
    out = np.zeros_like(lab)
    names = {}
    for i in range(h):
        for j in range(w):
            if lab[i, j]:
                r = find(lab[i, j])
                if r not in names: names[r] = len(names) + 1
                out[i, j] = names[r]
    return out, len(names)


def hog(a, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), clip=0.2):
    """Dalal-Triggs-lite as skimage does it: central-difference gradient,
    nearest-bin orientation vote per cell, L2-Hys over 2x2 sliding blocks."""
    a = np.asarray(a, float)
    gy = np.zeros_like(a); gx = np.zeros_like(a)
    gy[1:-1] = a[2:] - a[:-2];  gy[0] = a[1] - a[0];  gy[-1] = a[-1] - a[-2]
    gx[:, 1:-1] = a[:, 2:] - a[:, :-2]; gx[:, 0] = a[:, 1] - a[:, 0]; gx[:, -1] = a[:, -1] - a[:, -2]
    mag = np.hypot(gy, gx)
    ori = (np.arctan2(gy, gx) % np.pi) * orientations / np.pi   # 0..9 unsigned
    cy, cx = pixels_per_cell
    ny, nx = a.shape[0] // cy, a.shape[1] // cx
    H = np.zeros((ny, nx, orientations))
    for i in range(ny):
        for j in range(nx):
            mo = mag[i*cy:(i+1)*cy, j*cx:(j+1)*cx].ravel()
            ob = np.clip(ori[i*cy:(i+1)*cy, j*cx:(j+1)*cx].astype(int).ravel(), 0, orientations-1)
            np.add.at(H[i, j], ob, mo)
    by, bx = cells_per_block
    blocks = []
    for i in range(ny - by + 1):
        for j in range(nx - bx + 1):
            v = H[i:i+by, j:j+bx].ravel()
            n = np.linalg.norm(v)
            if n > 1e-12: v = v / n
            v = np.clip(v, 0, clip)
            n = np.linalg.norm(v)
            if n > 1e-12: v = v / n
            blocks.append(v)
    return np.concatenate(blocks)


def selfcheck():
    from scipy import ndimage as ndi
    from skimage.feature import hog as sk_hog
    from PIL import Image
    import glob
    rng = np.random.RandomState(0)
    a = rng.rand(60, 80)
    assert np.allclose(max_filter(a, 7), ndi.maximum_filter(a, 7)), "max_filter"
    assert np.allclose(min_filter(a, 9), ndi.minimum_filter(a, 9)), "min_filter"
    m = rng.rand(40, 40) > 0.7
    l1, n1 = label4(m); l2, n2 = ndi.label(m)
    same = (l1 > 0) == (l2 > 0)
    assert n1 == n2 and same.all(), "label4"
    imgs = glob.glob(str(REPO_ROOT / "data/processed_v2s/test/*/*.jpg"))
    if imgs:
        im = np.asarray(Image.open(imgs[0]).convert("L").resize((128, 160)), float) / 255.
        h1 = hog(im, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
        h2 = sk_hog(im, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
        corr = np.corrcoef(h1, h2)[0, 1]
        print(f"selfcheck morphology: filters/labels exact, HOG corr vs skimage={corr:.4f}")
        assert corr > 0.98, "HOG drift"
    else:
        print("selfcheck morphology: filters/labels exact (HOG vs skimage skipped: dataset not present)")
    return True


if __name__ == "__main__":
    import sys
    sys.exit(0 if selfcheck() else 1)
