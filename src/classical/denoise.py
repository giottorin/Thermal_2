"""Wavelet denoise sweep (PSNR/SSIM vs original) + build denoised dataset."""
import numpy as np, pywt
from PIL import Image
from pathlib import Path
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
from skimage.restoration import denoise_tv_chambolle

imgs = [np.asarray(Image.open(p).convert('L'))/255. for p in sorted(Path("data/processed/train").rglob("*.jpg"))[:60]]
def wdenoise(img, wavelet, mode):
    c = pywt.wavedec2(img, wavelet, level=3)
    sigma = np.median(np.abs(c[-1][0]))/0.6745
    thr = sigma*np.sqrt(2*np.log(img.size))
    new = [c[0]] + [tuple(pywt.threshold(d, thr, mode) for d in det) for det in c[1:]]
    rec = pywt.waverec2(new, wavelet)
    out = np.zeros_like(img); h = min(img.shape[0], rec.shape[0]); w = min(img.shape[1], rec.shape[1])
    out[:h,:w] = rec[:h,:w]
    return np.clip(out, 0, 1)

for w in ["haar","db4","sym8"]:
    for m in ["soft","hard"]:
        ps = np.mean([psnr(i, wdenoise(i,w,m), data_range=1) for i in imgs])
        ss = np.mean([ssim(i, wdenoise(i,w,m), data_range=1) for i in imgs])
        print(f"wavelet={w} thr={m}: PSNR={ps:.2f} SSIM={ss:.4f}")
for lam in [0.05,0.1,0.2]:
    ps = np.mean([psnr(i,denoise_tv_chambolle(i,weight=lam),data_range=1) for i in imgs])
    ss = np.mean([ssim(i,denoise_tv_chambolle(i,weight=lam),data_range=1) for i in imgs])
    print(f"TV lam={lam}: PSNR={ps:.2f} SSIM={ss:.4f}")

SRC=Path("data/processed"); DST=Path("data/processed_denoised")
for p in SRC.rglob("*.jpg"):
    out=DST/p.relative_to(SRC); out.parent.mkdir(parents=True,exist_ok=True)
    a=np.asarray(Image.open(p).convert('L'))/255.
    Image.fromarray((wdenoise(a,"db4","soft")*255).astype('uint8')).convert("RGB").save(out)
print("denoised:", len(list(DST.rglob("*.jpg"))))
