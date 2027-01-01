import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve
from PIL import Image
import matplotlib;matplotlib.use("Agg")
from matplotlib import pyplot as plt
from pathlib import Path
N=736;dy=[1280,3712];dx=[128,1152,2176,3200]
def load(name,decim,sigma=2.5):
 a=np.asarray(Image.open(name),float)
 H=(5760+decim-1)//decim;W=(4092+decim-1)//decim
 im=np.zeros((H,W),np.float32);m=np.zeros_like(im)
 for i in range(8):
  r,c=divmod(i,4);u=a[r*N:(r+1)*N,c*N:(c+1)*N]
  v=gaussian_filter(u,sigma)-gaussian_filter(u,sigma*7)
  v=v[::decim,::decim]
  v=np.clip(v,-40,40)
  # remove tile edges
  edge=8//decim+1;v=v[edge:-edge,edge:-edge]
  yy=dy[r]//decim+edge;xx=dx[c]//decim+edge
  im[yy:yy+v.shape[0],xx:xx+v.shape[1]]=v
  m[yy:yy+v.shape[0],xx:xx+v.shape[1]]=1
 return im,m
def cc(a,b):return fftconvolve(a,b[::-1,::-1],mode="full")
for d in [8,4]:
 for f in "abc":
  u,w=load(f"field_{f}_01.png",d,3.0);v,z=load(f"field_{f}_02.png",d,3.0)
  uv=cc(u,v);n=cc(w,z);x=cc(u,z);y=cc(w,v);x2=cc(u*u,z);y2=cc(w,v*v)
  cov=uv-x*y/np.maximum(n,1);vx=x2-x*x/np.maximum(n,1);vy=y2-y*y/np.maximum(n,1)
  r=cov/np.sqrt(np.maximum(vx*vy,1e-6))
  yy,xx=np.indices(r.shape)
  r[np.logical_or(n<n.max()*.2, (abs(yy-v.shape[0]+1)>1500/d)|(abs(xx-v.shape[1]+1)>1500/d))]=-1
  i=np.unravel_index(np.argmax(r),r.shape);off=(i[0]-v.shape[0]+1,i[1]-v.shape[1]+1)
  print(d,f,"shift for field02 -> 01",np.array(off)*d,"corr",r[i],"overlap",n[i]/w.sum(),flush=True)
  # best other far peaks
  r0=r.copy()
  for k in range(4):
   i=np.unravel_index(np.argmax(r0),r0.shape);off=(i[0]-v.shape[0]+1,i[1]-v.shape[1]+1)
   print("peak",k,np.array(off)*d,float(r0[i]))
   e=max(10,120//d);r0[max(i[0]-e,0):i[0]+e,max(i[1]-e,0):i[1]+e]=-1
  mid=(v.shape[0]-1,v.shape[1]-1);win=1500//d
  fig,ax=plt.subplots(figsize=(6,5));a=r[mid[0]-win:mid[0]+win+1,mid[1]-win:mid[1]+win+1];ax.imshow(a,cmap="viridis",extent=[-win*d,win*d,win*d,-win*d],vmin=0,vmax=max(.04,r.max()));ax.set_title(f"{f} decim {d}");fig.savefig(f"corr_{f}_{d}.png",dpi=100);plt.close(fig)
