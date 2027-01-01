import numpy as np
from scipy import ndimage,special
from PIL import Image
names=["reference_positive",*[f"field_{f}_{i:02d}" for f in "abc" for i in (1,2)]]
N=736; pix=2.1
# two alternative window geometries. Compute masked tiles once; then make subpatch spectra too.
configs=[(N,900),(512,720)]
transforms={}
for M,nbin in configs:
 q=np.fft.fftfreq(M,pix);u,v=np.meshgrid(q,q);r2=u*u+v*v;ang=np.arctan2(v,u)%np.pi;nb=8;ed=np.linspace(.012**2,.21**2,nbin+1);cent=(ed[:-1]+ed[1:])/2
 b=np.clip(np.searchsorted(ed,r2)-1,0,nbin-1);s=np.floor(ang/np.pi*nb).astype(int);good=(r2>=ed[0])&(r2<ed[-1]);idx=(s*nbin+b)[good];counts=np.bincount(idx,minlength=nb*nbin).reshape(nb,nbin);win=np.hanning(M)[:,None]*np.hanning(M)[None,:];transforms[M]=(cent,counts,idx,good,win,nb,nbin)
for mode in ("normal","linear"):
 arr={M:[] for M,_ in configs};coords={M:[] for M,_ in configs}
 for j,n in enumerate(names):
  im=np.asarray(Image.open(n+".png"),float);im=special.ndtri((im+.5)/256) if mode=="normal" else (im-127.5)/74
  for t in range(8):
   tile=im[t//4*N:(t//4+1)*N,t%4*N:(t%4+1)*N]
   b=ndimage.gaussian_filter(tile,6)-ndimage.gaussian_filter(tile,80);med=np.median(b);mad=np.median(abs(b-med));bad=abs(b-med)>max(.17,4.5*1.4826*mad);bad=ndimage.binary_dilation(bad,iterations=9);mask=ndimage.gaussian_filter((~bad).astype(float),6)
   tile=tile-ndimage.gaussian_filter(tile,30)
   for M,_ in configs:
    if mode=="linear" and M==512:continue
    cent,counts,idx,good,win,nb,nbin=transforms[M];offset=[0] if M==N else [0,N-M]
    for oy in offset:
     for ox in offset:
      mm=mask[oy:oy+M,ox:ox+M]*win;pp=tile[oy:oy+M,ox:ox+M];P=abs(np.fft.fft2(pp*mm))**2/np.sum(mm**2)
      rad=np.bincount(idx,weights=P[good],minlength=nb*nbin).reshape(nb,nbin)/np.maximum(counts,1)
      for s in range(nb):
       m=counts[s]>0;rad[s]=np.interp(cent,cent[m],rad[s,m])
      arr[M].append(rad.astype("float32"))
      if j==0:coords[M].append((128+1024*(t%4)+ox+M/2,1280+2432*(t//4)+oy+M/2))
  print(mode,n,flush=True)
 for M,_ in configs:
  if not arr[M]:continue
  cent,counts,*_=transforms[M];np.savez_compressed(f"spec_{mode}_{M}.npz",raw=np.asarray(arr[M]).reshape(7,-1,8,len(cent)),cent=cent,counts=counts,coords=coords[M])
