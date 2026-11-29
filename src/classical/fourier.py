"""Radial energy profile: thermal palette vs natural images (skimage samples)."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from skimage import data as skdata

def radial_profile(img):
    F = np.fft.fftshift(np.abs(np.fft.fft2(img.astype(float)))**2)
    h, w = F.shape; cy, cx = h//2, w//2
    y, x = np.indices(F.shape); r = np.sqrt((y-cy)**2 + (x-cx)**2).astype(int)
    prof = np.bincount(r.ravel(), F.ravel())
    return prof / prof.sum()

profs = []
for p in Path(f"data/{__import__('os').environ.get('DATA_DIR','processed')}/train").rglob("*.jpg"):
    pr = radial_profile(np.asarray(Image.open(p).convert('L')))
    profs.append(np.pad(pr, (0, max(0,100-len(pr))))[:100])
thermal = np.mean(profs, axis=0)

nat = np.mean([radial_profile(im)[:100] for im in
               [skdata.astronaut().mean(2), skdata.camera().astype(float),
                skdata.chelsea().mean(2), skdata.coffee().mean(2)]], axis=0)

plt.figure(figsize=(7,4))
plt.semilogy(thermal/thermal.max(), label="thermal (this dataset)")
plt.semilogy(nat/nat.max(), label="natural photos (skimage)")
plt.xlabel("radial frequency bin"); plt.ylabel("normalized spectral energy")
plt.legend(); plt.tight_layout()
plt.savefig("report/figures/fourier_radial.png", dpi=150)
print("low-freq share (first 10 bins): thermal=%.3f natural=%.3f"
      % (thermal[:10].sum(), nat[:10].sum()))
