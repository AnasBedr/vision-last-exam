import numpy as np,json,itertools,time
from pathlib import Path
names=["reference_positive",*[f"field_{f}_{i:02d}" for f in "abc" for i in (1,2)]]
ang=(np.arange(8)+.5)*np.pi/8;ca=np.cos(2*ang);sa=np.sin(2*ang);D=np.arange(0,120001,100);delta=np.arange(-10000,10001,50);ret=[]
for iv in (0,1,2,4,5,6,8,9):
 # ensure fit for this variant exists
 while True:
  try:
   F={(r["iv"],r["name"]):r for r in json.load(open("fits.json"))}
   if all((iv,n) in F for n in names):break
  except (FileNotFoundError,json.JSONDecodeError):pass
  time.sleep(1)
 z=np.load(f"corr_{iv}.npz");co=z["co"];si=z["si"];x=z["x"];y=z["y"];nt=len(x)
 for astig in (True,False):
  curves=[];planes=[]
  for j,n in enumerate(names):
   f=F[iv,n];d,g,h,A,B,phi=f["params"] if astig else [*f["top"][0][:3],0,0,0];planes.append(d+g*x+h*y)
   cur=np.zeros((nt,len(D)))
   for s in range(8):
    arg=D+A*ca[s]+B*sa[s]
    for t in range(nt):cur[t]+=np.interp(arg,D,co[j,t,s])*np.cos(phi)+np.interp(arg,D,si[j,t,s])*np.sin(phi)
   curves.append(cur/np.sqrt(8))
  for rad,prior in ((1400,.1),(2200,0),(2200,.4),(3000,.2)):
   pairs=[]
   for j in (1,3,5):
    prof=[];dg0=np.mean(planes[j+1]-planes[j]);d0s=np.arange(round(dg0/50)*50-1700,round(dg0/50)*50+1701,50)
    for t in range(nt):
     p1=planes[j][t];p2=planes[j+1][t];I1=np.arange(round(p1/50)*50-rad,round(p1/50)*50+rad+1,50);I2=I1[None,:]+delta[:,None]
     a=np.interp(I1,D,curves[j][t]);b=np.interp(I2,D,curves[j+1][t]);valid=(abs(I2-p2)<=rad)
     sc=a[None,:]+b-prior*((I1[None,:]-p1)**2+(I2-p2)**2)/1000**2;sc=np.where(valid,sc,-1000);prof.append(sc.max(axis=1))
    prof=np.asarray(prof)
    # broad continuous differential gradient search; y gradient constrained loosely around zero.
    gs=np.arange(-1.3,1.301,.025);hs=np.arange(-.20,.201,.04);G,H=np.meshgrid(gs,hs,indexing="ij");G=G.ravel();H=H.ravel();M=np.zeros((len(G),len(d0s)),np.float32)
    for t in range(nt):
     arg=(d0s[None,:]+G[:,None]*x[t]+H[:,None]*y[t]-delta[0])/50;arg=np.clip(arg,0,len(delta)-1.000001);ii=arg.astype(int);u=arg-ii;M+=(1-u)*prof[t,ii]+u*prof[t,ii+1]
    i,k=np.unravel_index(np.argmax(M),M.shape);best=[float(d0s[k]),float(G[i]),float(H[i]),float(M[i,k])]
    # exact nominal angular candidates; allow axis offsets ±5° and small slope corrections from common pretilt.
    p=[]
    for deg in (-9,-6,-3,3,6,9):
     theta=np.radians(deg);gg=2*2.1*np.tan(theta) # degree represents sign of image 01
     # shared specimen pretilt yields scale correction sec^2(pretilt), approximate max 5%.
     GG,HH=np.meshgrid(gg*np.array([.98,1.,1.02,1.05]),gg*np.tan(np.radians([-5,0,5])),indexing="ij");GG=GG.ravel();HH=HH.ravel();SS=np.zeros((len(GG),len(d0s)),np.float32)
     for t in range(nt):
      arg=(d0s[None,:]+GG[:,None]*x[t]+HH[:,None]*y[t]-delta[0])/50;arg=np.clip(arg,0,len(delta)-1.000001);ii=arg.astype(int);u=arg-ii;SS+=(1-u)*prof[t,ii]+u*prof[t,ii+1]
     q,k=np.unravel_index(np.argmax(SS),SS.shape);p.append(dict(deg=deg,score=float(SS[q,k]),d0=float(d0s[k]),dgx=float(GG[q]),dgy=float(HH[q])))
    row=dict(iv=iv,astig=astig,rad=rad,prior=prior,field=names[j][6],continuous=best,candidates=p);ret.append(row);pairs.append(row)
   poss=[]
   for perm in itertools.permutations((3,6,9)):
    for signs in itertools.product((-1,1),repeat=3):
     vals=tuple(a*b for a,b in zip(perm,signs));sc=sum(next(c["score"] for c in row["candidates"] if c["deg"]==v) for row,v in zip(pairs,vals));poss.append((sc,vals))
   best=sorted(poss,reverse=True);print(iv,astig,rad,prior,"continuous",np.round([p["continuous"][1]/2 for p in pairs],3),"TOP",best[:3],flush=True);json.dump(ret,open("paired_profile.json","w"),indent=2)
