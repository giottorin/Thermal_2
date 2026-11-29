"""Statistics from scratch: confusion matrix, accuracy, per-class and macro
precision/recall/F1, mean/std/median/quantile.

What the library does (sklearn.metrics / numpy): these are just counting
and arithmetic. sklearn's zero_division=0 convention: a class with no
true samples contributes recall=0, no predicted samples precision=0;
if either is 0 then F1=0 for that class.

Self-check: recompute acc/macroF1 from the 'cm' stored in every
runs/*.json and compare to what the pipeline recorded.
"""
import json
import numpy as np
from pathlib import Path

ROOT = Path("/Users/arina_1/PycharmProject/thermal2")


def confusion_matrix(yt, yp, n_classes=None):
    yt, yp = np.asarray(yt), np.asarray(yp)
    K = n_classes or int(max(yt.max(initial=0), yp.max(initial=0)) + 1)
    cm = np.zeros((K, K), int)
    np.add.at(cm, (yt, yp), 1)          # cm[true, pred] += 1
    return cm


def accuracy(yt, yp):
    yt, yp = np.asarray(yt), np.asarray(yp)
    return float((yt == yp).mean()) if len(yt) else 0.0


def precision_recall_f1(cm):
    """From counts, not from labels: TP on diagonal, FP is column mass off-diag,
    FN is row mass off-diag. Returns per-class arrays (P, R, F1)."""
    cm = np.asarray(cm, float)
    tp = np.diag(cm)
    pred = cm.sum(0)                    # column sums = predicted-as-c
    true = cm.sum(1)                    # row sums = truly-c
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.where(pred > 0, tp / pred, 0.0)
        R = np.where(true > 0, tp / true, 0.0)
        F = np.where(P + R > 0, 2 * P * R / (P + R), 0.0)
    return P, R, F


def macro_f1(cm):
    return float(precision_recall_f1(cm)[2].mean())


def mean(x):  return float(np.sum(x) / len(x))

def var(x, ddof=0):                     # np.var/np.std default: population (ddof=0)
    x = np.asarray(x, float); m = mean(x)
    return float(((x - m) ** 2).sum() / (len(x) - ddof))

def std(x, ddof=0): return float(np.sqrt(var(x, ddof)))

def quantile(x, q):
    """np.percentile default: linear interpolation between order stats.
    Position h = (n-1)*q; value = x[floor] + frac*(x[ceil]-x[floor])."""
    xs = np.sort(np.asarray(x, float)); h = (len(xs) - 1) * q
    lo, hi = int(h), min(int(h) + 1, len(xs) - 1)
    return float(xs[lo] + (h - lo) * (xs[hi] - xs[lo]))

def median(x): return quantile(x, 0.5)


def selfcheck():
    """Replay stored confusion matrices: our acc/F1 must equal what train.py
    (sklearn) recorded. Tolerance 1e-3 for float formatting."""
    ok, bad = [], []
    for f in sorted(ROOT.glob("runs/*.json")):
        try:
            r = json.loads(f.read_text())
        except Exception:
            continue
        if not isinstance(r, dict) or "cm" not in r or "macroF1" not in r:
            continue
        cm = np.array(r["cm"])
        a2, f2 = float(np.trace(cm) / cm.sum()), macro_f1(cm)
        da, df = abs(a2 - r["acc"]), abs(f2 - r["macroF1"])
        (ok if max(da, df) < 1e-3 else bad).append((f.name, round(da, 4), round(df, 4)))
    print(f"selfcheck metrics: {len(ok)} runs replayed OK, {len(bad)} mismatched")
    for b in bad: print("  MISMATCH", b)
    # spot-check vs sklearn itself on synthetic labels
    from sklearn.metrics import confusion_matrix as sk_cm, f1_score, accuracy_score
    rng = np.random.RandomState(0)
    yt, yp = rng.randint(0, 17, 500), rng.randint(0, 17, 500)
    assert np.array_equal(confusion_matrix(yt, yp, 17), sk_cm(yt, yp, labels=range(17)))
    assert abs(macro_f1(confusion_matrix(yt, yp, 17)) -
               f1_score(yt, yp, average="macro", zero_division=0)) < 1e-12
    assert abs(accuracy(yt, yp) - accuracy_score(yt, yp)) < 1e-12
    xs = rng.rand(211)
    assert abs(std(xs) - np.std(xs)) < 1e-12 and abs(quantile(xs, .25) - np.quantile(xs, .25)) < 1e-12
    print("selfcheck metrics: sklearn parity on synthetic labels OK")
    return not bad


if __name__ == "__main__":
    import sys; sys.exit(0 if selfcheck() else 1)
