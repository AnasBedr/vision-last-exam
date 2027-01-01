import numpy as np
from PIL import Image
from scipy import ndimage, special
import os
from pathlib import Path
ASSETS=Path(os.environ["VLE_WORKSPACE_DIR"])
files=["reference_positive",*[f"field_{field}_{i:02d}" for field in "abc" for i in (1,2)]]
N=736; pix=2.1;lam=.0197;cs=2.7e7
q=np.fft.fftfreq(N,pix); u,v=np.meshgrid(q,q);r2=u*u+v*v
th=np.arctan2(v,u)%np.pi
win=np.hanning(N)[:,None]*np.hanning(N)[None,:]
# q^2 bins fine enough for high D
lo=.012**2;hi=.21**2;nbin=850;nb=8
edges=np.linspace(lo,hi,nbin+1);cent=(edges[1:]+edges[:-1])/2
bins=np.clip(np.searchsorted(edges,r2)-1,0,nbin-1);sector=np.floor(th/np.pi*nb).astype(int);good=(r2>=lo)&(r2<hi)
idx=(sector*nbin+bins)[good];counts=np.bincount(idx,minlength=nbin*nb).reshape(nb,nbin)
stack=[];masks=[]
for name in files:
 im=np.asarray(Image.open(ASSETS/(name+".png")),float);im=special.ndtri((im+.5)/256)
 for i in range(8):
  tile=im[i//4*N:(i//4+1)*N,(i%4)*N:(i%4+1)*N]
  # remove high contrast small/large structures: detect 4-20 pixel blur deviations in robust units
  b=ndimage.gaussian_filter(tile,6)-ndimage.gaussian_filter(tile,80)
  med=np.median(b);mad=np.median(np.abs(b-med))
  bad=(np.abs(b-med)>max(0.17,4.5*1.4826*mad))
  # smooth apodization to suppress dark gold beads and edge structures
  bad=ndimage.binary_dilation(bad,iterations=10)
  mask=ndimage.gaussian_filter((~bad).astype(float),6)*win
  # remove slow variation (not CTF bandwidth)
  tile=tile-ndimage.gaussian_filter(tile,30)
  P=abs(np.fft.fft2(tile*mask))**2/np.sum(mask**2)
  rad=np.bincount(idx,weights=P[good],minlength=nbin*nb).reshape(nb,nbin)/np.maximum(1,counts)
  # fill sparse bins then smooth baseline by width vs q^2 (local span 0.002)
  for s in range(nb):
   m=counts[s]>0;rad[s]=np.interp(cent,cent[m],rad[s,m])
  stack.append(rad);masks.append(np.mean(bad))
raw=np.asarray(stack).reshape(7,8,nb,nbin)
print("masked fractions",np.array(masks).reshape(7,8))

# calculate normalized residual ratio; remove common background across tiles
for smooth in (12,25,45):
 bkg=ndimage.gaussian_filter1d(raw,smooth,axis=-1)
 y=raw/np.maximum(bkg,1e-6)-1
 med=np.median(y,axis=(0,1))
 # spatially common camera spectral artifacts: leave uncorrected variant as well
 for sub in (0,1):
  yy=y-sub*med
  Dgrid=np.arange(0,120001,100)
  phase=2*np.pi*lam*Dgrid[:,None]*cent[None,:]-np.pi*cs*lam**3*cent[None,:]**2
  # include 0.07 amplitude contrast shift
  Cs=-np.cos(phase+0.14);Ss=np.sin(phase+0.14)
  for band in ((.02,.10),(.025,.16),(.045,.20),(.015,.055),(.03,.12)):
   if (smooth,sub,*band) not in [(25,0,.025,.16),(12,0,.025,.16),(25,1,.025,.16),(25,0,.02,.1),(25,1,.02,.1),(25,0,.03,.12),(25,1,.03,.12),(25,0,.045,.2),(25,1,.045,.2),(12,0,.045,.2)]: continue
   low,high=band
   w=np.sqrt(counts)*(cent>=low**2)*(cent<=high**2)
   # expected standard error of PSD ratio ~1/sqrt(counts), matched filter weight ~counts
   # normalize sector shape weights to unit noise variance (effective samples smaller due to window)
   ns=np.sqrt(np.einsum("db,sb->sd",Cs**2,w*w));ss=np.sqrt(np.einsum("db,sb->sd",Ss**2,w*w))
   co=np.einsum("db,itsb,sb->itsd",Cs,yy,w*w,optimize=True)/np.maximum(ns,1e-9)
   si=np.einsum("db,itsb,sb->itsd",Ss,yy,w*w,optimize=True)/np.maximum(ss,1e-9)
   np.savez(f"corr_{smooth}_{sub}_{low}_{high}.npz",co=co,si=si,Dgrid=Dgrid)
   overall=co.sum(axis=2)/np.sqrt(nb)
   print(smooth,sub,band,"peak median",np.median(Dgrid[np.argmax(overall,axis=-1)],axis=1),"peak score",np.median(np.max(overall,axis=-1),axis=1))
