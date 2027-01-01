import numpy as np,json,time
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from pathlib import Path
names=["reference_positive",*[f"field_{f}_{i:02d}" for f in "abc" for i in (1,2)]]
ang=(np.arange(8)+.5)*np.pi/8;ca=np.cos(2*ang);sa=np.sin(2*ang)
variants=[("normal",736,20,0,.025,.16),("normal",736,20,0,.045,.20),("normal",736,20,0,.03,.12),("normal",736,20,1,.025,.16),("normal",512,16,0,.025,.16),("normal",512,16,0,.045,.20),("normal",512,16,0,.035,.14),("normal",512,16,0,.02,.10),("linear",736,20,0,.025,.16),("linear",736,20,0,.045,.20),("linear",736,20,1,.035,.14)]
res=[]
for iv,(mode,M,smooth,sub,lo,hi) in enumerate(variants):
 fn=Path(f"spec_{mode}_{M}.npz")
 while not fn.exists():time.sleep(1)
 # small wait before opening written archive
 time.sleep(.5);z=np.load(fn);raw=z["raw"];cent=z["cent"];counts=z["counts"];x,y=z["coords"].T;x=x-x.mean();y=y-y.mean();nt=len(x)
 bg=gaussian_filter1d(raw,smooth,axis=-1);r=raw/np.maximum(bg,1e-7)-1;r-=sub*np.median(r,axis=(0,1));D=np.arange(0,120001,100);ph=2*np.pi*.0197*D[:,None]*cent[None,:]-np.pi*2.7e7*.0197**3*cent[None,:]**2;C=-np.cos(ph+.14);S=np.sin(ph+.14);w=np.sqrt(counts)*(cent>lo**2)*(cent<hi**2);nc=np.sqrt(np.einsum("db,sb->sd",C*C,w*w));ns=np.sqrt(np.einsum("db,sb->sd",S*S,w*w));co=np.einsum("db,itsb,sb->itsd",C,r,w*w,optimize=True)/np.maximum(nc,1e-9);si=np.einsum("db,itsb,sb->itsd",S,r,w*w,optimize=True)/np.maximum(ns,1e-9);co=gaussian_filter1d(co,1.2,axis=-1);si=gaussian_filter1d(si,1.2,axis=-1)
 # retain fewer intermediate arrays; per-view profiles can be regenerated if needed
 if iv in (0,1,2,4,5,6,8,9):np.savez_compressed(f"corr_{iv}.npz",co=co.astype("float32"),si=si.astype("float32"),x=x,y=y)
 D0=np.arange(12000,65001,100);gg=np.arange(-3,3.001,.1);hh=np.arange(-.8,.801,.1);G,H=np.meshgrid(gg,hh,indexing="ij");G=G.ravel();H=H.ravel()
 for j,n in enumerate(names):
  a=co[j].sum(axis=1)/np.sqrt(8);mat=np.zeros((len(G),len(D0)),np.float32)
  for t in range(nt):
   arg=np.clip(((D0[None,:]+G[:,None]*x[t]+H[:,None]*y[t])/100).astype(np.float32),0,1199.99);ii=arg.astype(int);f=arg-ii;mat+=(1-f)*a[t,ii]+f*a[t,ii+1]
  best=[];work=mat.copy()
  for _ in range(4):
   i,k=np.unravel_index(np.argmax(work),work.shape);best.append([float(D0[k]),float(G[i]),float(H[i]),float(work[i,k])]);work[np.ix_((abs(G-G[i])<.26)&(abs(H-H[i])<.24),abs(D0-D0[k])<1300)]=-np.inf
  def obj(p):
   d,g,h,A,B,phi=p;arg=np.clip((d+g*x[:,None]+h*y[:,None]+A*ca+B*sa)/100,1,1199);ii=arg.astype(int);f=arg-ii;c=np.take_along_axis(co[j],ii[:,:,None],axis=-1)[:,:,0]*(1-f)+np.take_along_axis(co[j],(ii+1)[:,:,None],axis=-1)[:,:,0]*f;s=np.take_along_axis(si[j],ii[:,:,None],axis=-1)[:,:,0]*(1-f)+np.take_along_axis(si[j],(ii+1)[:,:,None],axis=-1)[:,:,0]*f;return -np.sum(c*np.cos(phi)+s*np.sin(phi))/np.sqrt(8)
  fits=[]
  for d,g,h,v in best[:3]:
   for A,B in ((0,0),(600,0),(-600,0),(0,600),(0,-600)):
    b=minimize(obj,[d,g,h,A,B,0],method="Powell",bounds=[(d-1600,d+1600),(max(-3,g-.4),min(3,g+.4)),(-.8,.8),(-2400,2400),(-2400,2400),(-.35,.35)],options={"maxiter":50,"xtol":.001});fits.append(b)
  b=min(fits,key=lambda z:z.fun);r=dict(iv=iv,M=M,lo=lo,hi=hi,name=n,params=b.x.tolist(),top=best,score=float(-b.fun));res.append(r);print(iv,n,np.round(best[0],2),np.round(b.x,2),round(-b.fun,2),flush=True)
 g=np.array([a["params"][1] for a in res[-7:]]);print("PAIR",iv,np.round((g[1::2]-g[2::2])/2,3),flush=True);json.dump(res,open("fits.json","w"),indent=2)
