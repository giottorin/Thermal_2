"""Extra report figures: wavelet decomposition panel + high-pass comparison."""
import numpy as np, pywt, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from skimage import data as skdata

# 1) wavelet decomposition on a thermal frame
from pathlib import Path as _P
_DD = __import__('os').environ.get('DATA_DIR', 'processed')
img = np.asarray(Image.open(sorted(_P(f"data/{_DD}/train/cup").glob("*.jpg"))[0])
    .convert('L'), float)/255.
c = pywt.wavedec2(img, 'db4', level=2)
fig, axes = plt.subplots(2,4, figsize=(12,6))
axes[0,0].imshow(img,cmap='gray'); axes[0,0].set_title('original')
axes[0,1].imshow(c[0],cmap='gray'); axes[0,1].set_title('LL (approx)')
titles=['LH','HL','HH']
flat=[(f'L{i+1} {titles[j]}',d) for i,det in enumerate(c[1:]) for j,d in enumerate(det)]
for ax,(t,d) in zip(axes.ravel()[2:],flat):
    ax.imshow(np.abs(d),cmap='gray'); ax.set_title(t)
for ax in axes.ravel(): ax.axis('off')
plt.tight_layout(); plt.savefig("report/figures/wavelet_decomp.png",dpi=150)

# 2) high-pass: thermal vs natural photo
def highpass(img,frac=0.125):
    F=np.fft.fftshift(np.fft.fft2(img))
    h,w=F.shape; m=np.ones((h,w)); cy,cx=h//2,w//2
    yy,xx=np.ogrid[:h,:w]; m[(yy-cy)**2+(xx-cx)**2 < (frac*min(h,w))**2]=0
    return np.abs(np.fft.ifft2(np.fft.ifftshift(F*m)))
th=highpass(img); nat=highpass(skdata.camera().astype(float)/255.)
fig,axes=plt.subplots(1,2,figsize=(8,4))
axes[0].imshow(th,cmap='gray');axes[0].set_title('thermal high-pass')
axes[1].imshow(nat,cmap='gray');axes[1].set_title('natural high-pass')
for ax in axes: ax.axis('off')
plt.tight_layout(); plt.savefig("report/figures/highpass.png",dpi=150)
print("figures saved")
