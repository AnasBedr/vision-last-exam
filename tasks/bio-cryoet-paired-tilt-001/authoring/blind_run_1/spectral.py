import numpy as np
from pathlib import Path
from PIL import Image
from scipy.signal.windows import tukey
from scipy.fft import fft2
from scipy.ndimage import gaussian_filter
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
files=[str(p) for p in sorted(Path(".").glob("field_*.png"))]+["reference_positive.png"]
for n,offsets,alpha in [(736,[0],.4),(512,[0,112,224],.65),(400,[0,168,336],.5)]:
 s_edges=np.linspace(0,.057,801);s=(s_edges[:-1]+s_edges[1:])/2;kang=8
 f=np.fft.fftfreq(n,d=2.1);fx,fy=np.meshgrid(f,f)
 ss=fx**2+fy**2;phi=np.arctan2(fy,fx)%np.pi
 k=np.digitize(ss,s_edges)-1;a=np.minimum(kang-1,(phi/np.pi*kang).astype(int))
 ok=(k>=0)&(k<len(s));idx=(a*len(s)+k)[ok]
 count=np.bincount(idx,minlength=kang*len(s)).reshape(kang,len(s))
 window=np.outer(tukey(n,alpha),tukey(n,alpha));w2=window**2
 xy=[];Power=[]
 for name in files:
  im=np.asarray(Image.open(name),float); local=[]
  for i in range(8):
   r,c=divmod(i,4);tile=im[r*736:(r+1)*736,c*736:(c+1)*736]
   for oy in offsets:
    for ox in offsets:
     if name==files[0]:
      xy.append([2.1*(128+1024*c+ox+(n-1)/2-2045.5),2.1*(1280+2432*r+oy+(n-1)/2-2879.5)])
     t=tile[oy:oy+n,ox:ox+n]
     F=fft2((t-(t*w2).sum()/w2.sum())*window)
     p=np.abs(F)**2
     local.append(np.bincount(idx,p[ok],minlength=kang*len(s)).reshape(kang,len(s)))
  Power.append(local)
 P=(np.array(Power)/np.maximum(count,1)).astype(np.float32)
 np.savez_compressed(f"power{n}.npz",P=P,count=count,s=s,xy=xy,files=files)
 print(n,P.shape,flush=True)
 del P
fig,ax=plt.subplots(7,1,figsize=(12,19))
for j,name in enumerate(files):
 im=np.asarray(Image.open(name),float)
 v=gaussian_filter(im,2)-gaussian_filter(im,20)
 ax[j].imshow(v,cmap="gray",vmin=-20,vmax=20);ax[j].set_title(name);ax[j].axis("off")
fig.tight_layout();fig.savefig("overview.png",dpi=90)
