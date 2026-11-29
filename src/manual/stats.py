"""Inferential statistics from scratch: bootstrap CI and McNemar's test.

bootstrap_ci(values, stat): resample n points with replacement B times,
recompute the statistic each time, take the 2.5/97.5 percentiles.
Non-parametric -- no normality assumption, correct even for macroF1.

bootstrap_f1_cm(cm): the test-set macroF1 CI without storing predictions.
The confusion matrix IS the empirical joint distribution of (true,pred):
resampling rows of counts ~ Multinomial re-simulates the test sample.
Valid because items are iid given the split (which for v2s they are --
that is exactly what the session-aware split bought us).

mcnemar(b, c): comparing two classifiers on the same test items.
b = A right / B wrong,  c = A wrong / B right.  Under H0 the two models
are equally good and b,c are symmetric: b ~ Binomial(b+c, 0.5).
Exact binomial when b+c < 25, chi^2 with continuity correction else.
"""
import numpy as np


def bootstrap_ci(values, stat=np.mean, B=10000, seed=0, alpha=0.05):
    x = np.asarray(values, float)
    rng = np.random.RandomState(seed)
    s = np.array([stat(x[rng.randint(0, len(x), len(x))]) for _ in range(B)])
    return float(np.quantile(s, alpha / 2)), float(np.quantile(s, 1 - alpha / 2)), float(stat(x))


def _f1_from_cm(cm):
    tp = np.diag(cm).astype(float)
    pred = cm.sum(0); true = cm.sum(1)
    P = np.where(pred > 0, tp / pred, 0.0)
    R = np.where(true > 0, tp / true, 0.0)
    F = np.where(P + R > 0, 2 * P * R / (P + R), 0.0)
    return float(F.mean())

def bootstrap_f1_cm(cm, B=2000, seed=0):
    """Resample the multinomial over cm cells -> distribution of macroF1."""
    cm = np.asarray(cm, int); n = int(cm.sum())
    p = (cm / n).ravel()
    rng = np.random.RandomState(seed)
    draws = rng.multinomial(n, p, size=B).reshape(B, *cm.shape)
    s = np.array([_f1_from_cm(d) for d in draws])
    return (float(np.quantile(s, .025)), float(np.quantile(s, .975)),
            _f1_from_cm(cm))


def mcnemar(b, c):
    """Two-sided p-value for discordant counts b,c."""
    n = b + c
    if n == 0: return 1.0
    if n < 25:
        from math import comb
        k = min(b, c)
        return float(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n))
    chi2 = (abs(b - c) - 1) ** 2 / n
    from math import erfc, sqrt
    return float(erfc(sqrt(chi2 / 2)))            # chi2_1 survival function


def selfcheck():
    # bootstrap sanity: mean of normals -> CI covers true mean ~95% of time
    rng = np.random.RandomState(0)
    cover = 0
    for _ in range(100):
        x = rng.normal(5, 2, 40)
        lo, hi, _ = bootstrap_ci(x, B=500, seed=1)
        cover += lo <= 5 <= hi
    assert 88 <= cover <= 99, cover
    # McNemar parity: scipy removed mcnemar (now statsmodels); validate the
    # formula against library primitives instead -- exact binomial tail and
    # chi2 survival function.
    from scipy.stats import binom, chi2 as chi2d
    for b, c in [(8, 2), (30, 10), (0, 0), (12, 12)]:
        n = b + c
        if n == 0: ref = 1.0
        elif n < 25: ref = min(1.0, 2 * binom.cdf(min(b, c), n, 0.5))
        else: ref = chi2d.sf((abs(b - c) - 1) ** 2 / n, 1)
        assert abs(mcnemar(b, c) - ref) < 0.01, (b, c, mcnemar(b, c), ref)
    # bootstrap_f1 on a real stored cm
    import json
    from pathlib import Path
    f = sorted(Path("runs").glob("*_ft_resnet18_s0_nall.json"))
    if f:
        r = json.loads(f[0].read_text())
        lo, hi, pt = bootstrap_f1_cm(np.array(r["cm"]))
        assert lo <= pt <= hi and hi - lo < 0.5
        print(f"  real-cm bootstrap: macroF1={pt:.3f} CI95=[{lo:.3f},{hi:.3f}] ({f[0].name})")
    print(f"selfcheck stats: bootstrap coverage {cover}/100, McNemar parity OK")
    return True


if __name__ == "__main__":
    import sys, os
    os.chdir("/Users/arina_1/PycharmProject/thermal2")
    sys.exit(0 if selfcheck() else 1)
