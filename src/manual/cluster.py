"""Algorithms from scratch: k-NN vote, Lloyd's k-means (k-means++ init), Otsu.

kNN (morpho_baseline.py uses sklearn KNeighborsClassifier(3)):
  dist^2 trick  ||a-b||^2 = ||a||^2 + ||b||^2 - 2<a,b>  -- one matmul instead
  of N*M pairwise loops; tie-break: lowest label (sklearn uniform weights).

k-means (newton.py uses sklearn KMeans(2, n_init=10)):
  Lloyd's algorithm: assign each point to nearest centroid, recompute
  centroids, repeat to fixpoint. Init = k-means++: first centre uniform,
  next centres drawn with probability proportional to dist^2 to nearest
  existing centre -- spreads starts across the data. n_init restarts,
  keep the run with minimal inertia (within-cluster sum of squares).

Otsu (morpho_baseline.py uses skimage.filters.threshold_otsu):
  pick threshold t maximising between-class variance
    sigma_b^2(t) = w0 w1 (mu0 - mu1)^2
  computed from the 256-bin histogram in O(256) with cumulative sums.
"""
import numpy as np
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def knn_predict(Xtr, ytr, Xte, k=3):
    Xtr, Xte = np.asarray(Xtr, float), np.asarray(Xte, float)
    ytr = np.asarray(ytr)
    d2 = (Xte**2).sum(1)[:, None] + (Xtr**2).sum(1)[None, :] - 2 * Xte @ Xtr.T
    order = np.argsort(d2, axis=1)[:, :k]
    out = []
    for row in order:
        labs, cnt = np.unique(ytr[row], return_counts=True)
        out.append(labs[np.argmax(cnt)])          # argmax -> first max = lowest label
    return np.array(out, dtype=ytr.dtype)


def kmeans(X, k, n_init=10, seed=0, iters=300):
    X = np.asarray(X, float)
    rng = np.random.RandomState(seed)
    best = None
    for _ in range(n_init):
        # k-means++ init
        cent = [X[rng.randint(len(X))]]
        for _ in range(k - 1):
            d2 = np.min(((X[:, None, :] - np.array(cent)[None]) ** 2).sum(-1), axis=1)
            cent.append(X[rng.choice(len(X), p=d2 / d2.sum())])
        cent = np.array(cent)
        for _ in range(iters):
            lab = ((X[:, None, :] - cent[None]) ** 2).sum(-1).argmin(1)
            new = np.array([X[lab == c].mean(0) if (lab == c).any() else cent[c]
                            for c in range(k)])
            if np.allclose(new, cent): cent = new; break
            cent = new
        inertia = float(((X - cent[lab]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, lab.copy(), cent.copy())
    return best[1], best[2], best[0]              # labels, centroids, inertia


def otsu(img, bins=256):
    """img in [0,1] float or 0..255 int. Returns threshold on img's scale."""
    a = np.asarray(img, float).ravel()
    lo, hi = a.min(), a.max()
    if hi == lo: return float(lo)
    hist, edges = np.histogram(a, bins=bins, range=(lo, hi))
    centres = (edges[:-1] + edges[1:]) / 2
    w = np.cumsum(hist)                            # cumulative class weights
    s = np.cumsum(hist * centres)                  # cumulative class sums
    W, S = w[-1], s[-1]
    w0, w1 = w / W, 1 - w / W
    with np.errstate(divide="ignore", invalid="ignore"):
        mu0 = np.where(w > 0, s / w, 0)
        mu1 = np.where(W - w > 0, (S - s) / (W - w), 0)
    sb2 = w0 * w1 * (mu0 - mu1) ** 2
    sb2[w == 0] = sb2[w == W] = -1                 # degenerate splits excluded
    return float(centres[int(np.argmax(sb2))])


def selfcheck():
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.cluster import KMeans
    rng = np.random.RandomState(1)
    Xtr, Xte = rng.randn(300, 50), rng.randn(120, 50)
    ytr = np.array([f"c{i}" for i in rng.randint(0, 7, 300)])
    ref = KNeighborsClassifier(3).fit(Xtr, ytr).predict(Xte)
    assert (knn_predict(Xtr, ytr, Xte, 3) == ref).mean() > 0.98, "kNN mismatch"
    # k-means on a clearly bimodal 1-D signal (like the newton series)
    y = np.concatenate([rng.normal(0.3, .03, 60), rng.normal(0.8, .04, 40)])
    lab, cent, iner = kmeans(y.reshape(-1, 1), 2, n_init=10, seed=0)
    ref_lab = KMeans(2, n_init=10, random_state=0).fit_predict(y.reshape(-1, 1))
    agree = max((lab == ref_lab).mean(), (lab == 1 - ref_lab).mean())
    assert agree > 0.95, f"kmeans agreement {agree}"
    # Otsu vs skimage
    from skimage.filters import threshold_otsu
    from PIL import Image
    import glob
    imgs = glob.glob(str(REPO_ROOT / "data/processed_v2s/train/*/*.jpg"))
    if imgs:
        im = np.asarray(Image.open(imgs[0]).convert("L"), float) / 255.
        assert abs(otsu(im) - threshold_otsu(im)) < 0.01
        print("selfcheck cluster: kNN vs sklearn, k-means vs sklearn, Otsu vs skimage OK")
    else:
        print("selfcheck cluster: kNN vs sklearn, k-means vs sklearn OK (Otsu vs skimage skipped: dataset not present)")
    return True


if __name__ == "__main__":
    import sys
    sys.exit(0 if selfcheck() else 1)
