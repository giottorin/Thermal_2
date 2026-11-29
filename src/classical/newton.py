"""Newton's law of cooling on the long capture series.

Two largest phash groups in IMGS (121 + 104 frames) are suspected multi-hour
series of a cooling object. For each series: UI-crop -> luminance -> object
temperature proxy = mean of pixels above the 85th percentile. Fit
T(t) = T_inf + A*exp(-t/tau) via scipy curve_fit. Report params + R2 + figure.
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from scipy.optimize import curve_fit

ROOT = Path("/Users/arina_1/PycharmProject/thermal2")
D = Path("/Users/arina_1/Documents/диплом /IMGS")
series = json.loads(Path("/tmp/bigseries.json").read_text())

def ts(name):  # 20210503-054407.jpg -> seconds of day
    h, m, s = int(name[9:11]), int(name[11:13]), int(name[13:15])
    return h*3600 + m*60 + s

def ui_crop(im):
    w, h = im.size
    return im.crop((int(w*0.04), int(h*0.12), int(w*0.94), int(h*0.88)))

def proxy(p):
    a = np.asarray(ui_crop(Image.open(p).convert('L')), float)/255.
    thr = np.percentile(a, 85)
    return a[a >= thr].mean()

from sklearn.cluster import KMeans
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
out = {}
for k, names in series.items():
    pts = sorted(((ts(n), n) for n in names))
    t = np.array([x[0] for x in pts], float)
    t -= t[0]
    y = np.array([proxy(D/x[1]) for x in pts])
    # series contain two interleaved scenes -> split by proxy value
    lab = KMeans(2, n_init=10, random_state=0).fit_predict(y.reshape(-1,1))
    ax = axes[int(k)]
    for c in (0,1):
        m = lab==c; tc, yc = t[m], y[m]
        ax.plot(tc/60, yc, '.', ms=3, label=f"cluster {c}")
        # fit Newton only on the cooling phase (after the peak)
        i = np.argmax(yc); tcf, ycf = tc[i:]-tc[i], yc[i:]
        def f(t, Tinf, A, tau): return Tinf + A*np.exp(-t/tau)
        try:
            popt, _ = curve_fit(f, tcf, ycf, p0=[ycf.min(), ycf.max()-ycf.min(), 600],
                                bounds=([0,0,1],[1,2,1e6]), maxfev=20000)
            yhat = f(tcf, *popt)
            r2 = 1 - ((ycf-yhat)**2).sum()/((ycf-ycf.mean())**2).sum()
            out[f"series{k}_cl{c}"] = {"n": int(m.sum()), "T_inf": round(float(popt[0]),4),
                "amplitude": round(float(popt[1]),4), "tau_sec": round(float(popt[2]),1),
                "R2": round(float(r2),3)}
            xs = np.linspace(0, tcf[-1], 100)
            ax.plot((xs+tcf[0])/60, f(xs,*popt), '-',
                    label=f"c{c}: tau={popt[2]:.0f}s R2={r2:.2f}")
        except Exception as e:
            out[f"series{k}_cl{c}"] = {"n": int(m.sum()), "fit_error": str(e)}
    ax.set_xlabel("minutes since series start"); ax.set_ylabel("hot-pixel mean (a.u.)")
    ax.set_title(f"series{k}: {len(t)} frames, 2 sub-scenes"); ax.legend(fontsize=7)

plt.tight_layout(); plt.savefig(ROOT/"report/figures/newton_cooling.png", dpi=150)
Path(ROOT/"runs/newton.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
