"""From-scratch denoising: manual Haar wavelet + manual TV (Chambolle).

Math in this file is the report's applied-math section, so implement it
literally, no library calls for the transforms.

Haar DWT (1 level, rows then cols):
    a = (x[::2] + x[1::2]) / sqrt(2)      # approximation (low-pass)
    d = (x[::2] - x[1::2]) / sqrt(2)      # detail        (high-pass)
  level k = apply recursively to a.
  Inverse: interleave (a+d)/sqrt(2) and (a-d)/sqrt(2).

Donoho soft threshold:  T(c) = sign(c) * max(|c| - lam, 0),
  sigma_hat = median(|HH_finest|) / 0.6745,  lam = sigma_hat * sqrt(2 ln N).

Total Variation (Chambolle 2004, projected gradient on the dual):
  min_x  ||x - y||^2 / 2 + lam * TV(x),   TV(x) = sum |grad x|
  solved by iterating on dual field p:
    p <- proj_{|p|<=1} ( p + (dt/lam) * grad(div p - y/lam) )
  x = y - lam * div p
"""
import numpy as np
import pywt
from PIL import Image
from pathlib import Path
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
from skimage.restoration import denoise_tv_chambolle

S = np.sqrt(2.0)

def haar_fwd(a, levels):
    """2D Haar DWT -> [LL, [(LH,HL,HH)_lvl ...]]  (coarse->fine as pywt order)
    Input must be divisible by 2**levels (pad beforehand)."""
    def _axis(a, ax):
        lo = (np.take(a, range(0, a.shape[ax]-a.shape[ax]%2, 2), ax)
              + np.take(a, range(1, a.shape[ax], 2), ax)) / S
        hi = (np.take(a, range(0, a.shape[ax]-a.shape[ax]%2, 2), ax)
              - np.take(a, range(1, a.shape[ax], 2), ax)) / S
        return lo, hi
    LL, dets = a, []
    for _ in range(levels):
        H, V = haar = _axis(LL, 1)          # split columns
        LL, HL = _axis(H, 0)                # rows of low part
        LH, HH = _axis(V, 0)                # rows of high part
        dets.insert(0, (LH, HL, HH))
    return LL, dets

def haar_inv(LL, dets):
    for LH, HL, HH in dets:
        # invert row-split of the low band: H was split into (LL, HL)
        H = np.empty((LL.shape[0]+HL.shape[0], LL.shape[1]), float)
        H[::2], H[1::2] = (LL+HL)/S, (LL-HL)/S
        # invert row-split of the high band: V was split into (LH, HH)
        V = np.empty((LH.shape[0]+HH.shape[0], LH.shape[1]), float)
        V[::2], V[1::2] = (LH+HH)/S, (LH-HH)/S
        # invert the column split: full columns were (H | V)
        LL = np.empty((H.shape[0], H.shape[1]+V.shape[1]), float)
        LL[:, ::2], LL[:, 1::2] = (H+V)/S, (H-V)/S
    return LL

def pad_to(a, mult):
    ph = (mult - a.shape[0] % mult) % mult; pw = (mult - a.shape[1] % mult) % mult
    return np.pad(a, ((0,ph),(0,pw)), mode='edge')

def wden_manual(img, levels=3):
    work = pad_to(img, 2**levels)
    LL, dets = haar_fwd(work, levels)
    sigma = np.median(np.abs(dets[-1][2])) / 0.6745
    lam = sigma * np.sqrt(2*np.log(work.size))
    dets = [tuple(np.sign(d)*np.maximum(np.abs(d)-lam, 0) for d in det) for det in dets]
    rec = haar_inv(LL, dets)
    return np.clip(rec[:img.shape[0],:img.shape[1]],0,1)

def div(p):
    """Divergence of vector field p=(px,py), backward differences (Neumann)."""
    px, py = p
    dx = np.zeros_like(px); dx[1:-1] = px[1:-1]-px[:-2]; dx[0]=px[0]; dx[-1]=-px[-2]
    dy = np.zeros_like(py); dy[:,1:-1] = py[:,1:-1]-py[:,:-2]; dy[:,0]=py[:,0]; dy[:,-1]=-py[:,-2]
    return dx+dy

def grad(u):
    gx = np.zeros_like(u); gx[:-1] = u[1:]-u[:-1]
    gy = np.zeros_like(u); gy[:,:-1] = u[:,1:]-u[:,:-1]
    return np.stack([gx,gy])

def tv_manual(y, lam=0.1, iters=200, dt=0.125):
    p = np.zeros((2,)+y.shape)
    for _ in range(iters):
        u = div(p) - y/lam          # gradient step on div p - y/lam
        p = p + dt*grad(u)
        n = np.maximum(1.0, np.sqrt((p**2).sum(0)))
        p /= n
    return np.clip(y - lam*div(p), 0, 1)

# ---- validation vs library ----
imgs = [np.asarray(Image.open(p).convert('L'))/255. for p in
        sorted(Path("data/processed_v2/train").rglob("*.jpg"))[:40]]
# 1) roundtrip sanity for manual DWT
a = pad_to(imgs[0], 8); LL,dets = haar_fwd(a,3); rec = haar_inv(LL,dets)
err = np.abs(rec[:a.shape[0],:a.shape[1]]-a[:rec.shape[0],:rec.shape[1]]).max()
print(f"haar roundtrip max err: {err:.2e}")

for name,fn,ref in [
    ("haar-soft manual", wden_manual,
     lambda i: np.clip(pywt.waverec2([pywt.wavedec2(i,'haar',level=3)[0]]+
        [tuple(pywt.threshold(d, np.median(np.abs(pywt.wavedec2(i,'haar',level=3)[-1][0]))/0.6745
               *np.sqrt(2*np.log(i.size)),'soft') for d in det)
        for det in pywt.wavedec2(i,'haar',level=3)[1:]],'haar')[:i.shape[0],:i.shape[1]],0,1)),
    ("tv manual lam=0.1", lambda i: tv_manual(i,0.1),
     lambda i: denoise_tv_chambolle(i,weight=0.1)),
]:
    ps_m = np.mean([psnr(i, fn(i), data_range=1) for i in imgs])
    ss_m = np.mean([ssim(i, fn(i), data_range=1) for i in imgs])
    ps_r = np.mean([psnr(i, ref(i), data_range=1) for i in imgs])
    ss_r = np.mean([ssim(i, ref(i), data_range=1) for i in imgs])
    print(f"{name}: manual PSNR={ps_m:.2f} SSIM={ss_m:.4f} | library PSNR={ps_r:.2f} SSIM={ss_r:.4f}")
