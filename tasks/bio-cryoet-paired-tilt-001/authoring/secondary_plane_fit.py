import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from pathlib import Path
import json, os
REFINE=os.environ.get("VLE_REFINE_ASTIG","0")=="1"
files=["reference_positive",*[f"field_{field}_{i:02d}" for field in "abc" for i in (1,2)]]
x=np.tile(np.array([128,1152,2176,3200])+368,2);y=np.repeat(np.array([1280,3712])+368,4)
x=x-x.mean();y=y-y.mean()
sec=(np.arange(8)+.5)*np.pi/8; ca=np.cos(2*sec);sa=np.sin(2*sec)
# physically broad search; do not force nominal candidates
D0s=np.arange(12000,60001,100)
gx=np.arange(-3.0,3.001,.05); gy=np.arange(-.45,.451,.05)
gxx,gyy=np.meshgrid(gx,gy,indexing="ij");gxx=gxx.ravel();gyy=gyy.ravel()
shift=(gxx[:,None,None]*x[None,:,None]+gyy[:,None,None]*y[None,:,None])
inds=((D0s[None,None,:]+shift)/100).astype(np.float32)
low=inds.astype(np.int32);frac=inds-low
# boundaries never exceed [0,120000] for this search
results=[]
variants=[(25,0,.025,.16),(12,0,.025,.16),(25,1,.025,.16),(25,0,.02,.1),(25,1,.02,.1),(25,0,.03,.12),(25,1,.03,.12),(25,0,.045,.2),(25,1,.045,.2),(12,0,.045,.2)]
for smooth,sub,lo,hi in variants:
 p=f"corr_{smooth}_{sub}_{lo}_{hi}.npz";a=np.load(p);D=a["Dgrid"];co=gaussian_filter1d(a["co"],1.5,axis=-1);si=gaussian_filter1d(a["si"],1.5,axis=-1)
 for k,name in enumerate(files):
  z=co[k].sum(axis=1)/np.sqrt(8)
  mat=np.zeros((len(gxx),len(D0s)))
  for i in range(8):mat+=(1-frac[:,i])*z[i,low[:,i]]+frac[:,i]*z[i,low[:,i]+1]
  j,d=np.unravel_index(np.argmax(mat),mat.shape)
  # retain several well-separated initial slope and D candidates
  top=[];work=mat.copy()
  for j0 in range(4):
   jm,dm=np.unravel_index(np.argmax(work),work.shape)
   top.append([D0s[dm],gxx[jm],gyy[jm],mat[jm,dm]])
   close=(abs(gxx-gxx[jm])<.25)&(abs(gyy-gyy[jm])<.15)

   work[np.ix_(close,abs(D0s-D0s[dm])<1500)]=-np.inf
  # sector-specific astigmatic correlation, local refinement
  def evaluate(v):
   d,g,h,A,B,ph=v
   arg=(d+g*x[:,None]+h*y[:,None]+A*ca[None,:]+B*sa[None,:])/100
   arg=np.clip(arg,1,1199)
   ii=arg.astype(int); f=arg-ii
   c=np.take_along_axis(co[k],ii[:,:,None],axis=-1)[:,:,0]*(1-f)+np.take_along_axis(co[k],(ii+1)[:,:,None],axis=-1)[:,:,0]*f
   s=np.take_along_axis(si[k],ii[:,:,None],axis=-1)[:,:,0]*(1-f)+np.take_along_axis(si[k],(ii+1)[:,:,None],axis=-1)[:,:,0]*f
   return -np.sum(c*np.cos(ph)+s*np.sin(ph))/np.sqrt(8)
  # use physical known phase small bound, astig ±2500, local small shifts; multi seeds
  fits=[]
  for d0,g0,h0,_ in (top[:3] if REFINE else []):
   for A,B in ((0,0),(600,0),(-600,0),(0,600),(0,-600)):
    guess=[d0,g0,h0,A,B,0]
    res=minimize(evaluate,guess,method="Powell",bounds=[(d0-1800,d0+1800),(max(-3,g0-.4),min(3,g0+.4)),(-.45,.45),(-2300,2300),(-2300,2300),(-.35,.35)],options={"maxiter":50,"xtol":.001})
    fits.append((res.fun,res.x))
  if fits:
   best=min(fits,key=lambda u:u[0]);d,g,h,A,B,ph=best[1]
  else:
   d,g,h,q=top[0]; A=B=ph=0.; best=(-float(q),np.array([d,g,h,A,B,ph]))
  out=dict(refined=REFINE,smooth=smooth,sub=sub,lo=lo,hi=hi,view=name,D=float(d),gx=float(g),gy=float(h),astig_c=float(A),astig_s=float(B),phase=float(ph),score=float(-best[0]),radial_top=[[float(t) for t in q] for q in top])
  results.append(out)
  print(p,name,"radial",[round(t,2) for t in top[0]],"astig",np.round(best[1],2),"score",round(-best[0],2),flush=True)
 with open("plane_fits.json","w") as f:json.dump(results,f,indent=2)
