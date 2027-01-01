import numpy as np,json,itertools,time
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from pathlib import Path
names=["reference_positive",*[f"field_{f}_{i:02d}" for f in "abc" for i in (1,2)]]
ang=(np.arange(8)+.5)*np.pi/8;ca=np.cos(2*ang);sa=np.sin(2*ang);out=[]
for iv in (11,12):
 base={11:0,12:4}[iv]
 while True:
  try:
   F={(r["iv"],r["name"]):r for r in json.load(open("fits.json"))}
   if all((base,n) in F for n in names):break
  except (FileNotFoundError,json.JSONDecodeError):pass
  time.sleep(1)
 z=np.load(f"corr_{iv}.npz");x=z["x"];y=z["y"];nt=len(x);grp=np.arange(nt)//(nt//8);ti=np.arange(nt)[:,None];ss=np.arange(8)[None,:]
 # smooth differentiable cubic interpolation on 100-angstrom defocus grid
 cs=CubicSpline(np.arange(1201),z["co"],axis=-1).c.transpose(0,2,3,4,1).astype(np.float32);sn=CubicSpline(np.arange(1201),z["si"],axis=-1).c.transpose(0,2,3,4,1).astype(np.float32)
 def spec(i,D,g,h,A,B,phi,e):
  arg=np.clip(10*D+g*x[:,None]/100+h*y[:,None]/100+10*A*ca+10*B*sa+10*e[grp,None],1.,1199.99);ii=arg.astype(int);u=arg-ii
  c=cs[:,i,ti,ss,ii];s=sn[:,i,ti,ss,ii];cv=((c[0]*u+c[1])*u+c[2])*u+c[3];sv=((s[0]*u+s[1])*u+s[2])*u+s[3];cd=(3*c[0]*u+2*c[1])*u+c[2];sd=(3*s[0]*u+2*s[1])*u+s[2];k=(cv*np.cos(phi)+sv*np.sin(phi))/np.sqrt(8);d=(cd*np.cos(phi)+sd*np.sin(phi))/np.sqrt(8);pp=(-cv*np.sin(phi)+sv*np.cos(phi))/np.sqrt(8)
  grad=np.array([10*d.sum(),np.sum(d*x[:,None])/100,np.sum(d*y[:,None])/100,10*np.sum(d*ca),10*np.sum(d*sa),pp.sum()]);eg=10*np.bincount(grp,d.sum(axis=1),minlength=8)
  return k.sum(),grad,eg
 def geometry(p,q,axis,deg):
  t=np.radians(deg);st=np.sin(t);ct=np.cos(t);den=ct+p*st;U=(p*ct-st)/den;V=q/den;cd=np.cos(axis);sd=np.sin(axis);a=2.1;g=a*(U*cd-V*sd);h=a*(U*sd+V*cd);Up=1/den**2;Vp=-q*st/den**2;gder=np.array([a*(Up*cd-Vp*sd),-a*sd/den,-h]);hder=np.array([a*(Up*sd+Vp*cd),a*cd/den,g]);return g,h,gder,hder
 for respen in (None,0.75):
  fields=[]
  for j in (1,3,5):
   r1=F[base,names[j]]["params"];r2=F[base,names[j+1]]["params"];p0=np.clip(np.tan((np.arctan(r1[1]/2.1)+np.arctan(r2[1]/2.1))/2),-.22,.22);q0=np.clip((r1[2]+r2[2])/(2*2.1),-.22,.22)
   scores=[]
   for deg in (-9,-6,-3,3,6,9):
    def obj(v):
     p,q,axis=v[:3];e=v[11:] if respen is not None else np.zeros(8);g,h,gd,hd=geometry(p,q,axis,deg);g2,h2,gd2,hd2=geometry(p,q,axis,-deg);s1,d1,e1=spec(j,v[3],g,h,*v[4:7],e);s2,d2,e2=spec(j+1,v[7],g2,h2,*v[8:11],e)
     grad=np.r_[d1[1]*gd+d1[2]*hd+d2[1]*gd2+d2[2]*hd2,d1[[0,3,4,5]],d2[[0,3,4,5]]];sc=s1+s2
     if respen is not None:sc-=respen*np.sum(e*e);grad=np.r_[grad,e1+e2-2*respen*e]
     return -sc,-grad
    bounds=[(-.25,.25),(-.25,.25),(-np.radians(5),np.radians(5)),(r1[0]/1000-2.5,r1[0]/1000+2.5),(-2.4,2.4),(-2.4,2.4),(-.35,.35),(r2[0]/1000-2.5,r2[0]/1000+2.5),(-2.4,2.4),(-2.4,2.4),(-.35,.35)]+([(-1.8,1.8)]*8 if respen is not None else [])
    seeds=[]
    for a in (base,0,1,2,4,5,6):
     if (a,names[j]) not in F:continue
     u=F[a,names[j]]["params"];v=F[a,names[j+1]]["params"];seeds.append([p0,q0,0,u[0]/1000,u[3]/1000,u[4]/1000,u[5],v[0]/1000,v[3]/1000,v[4]/1000,v[5]]+([0.]*8 if respen is not None else []))
    # combine alternative astig seeds separately in each view to reduce systematic aliasing
    if len(seeds)>1:
     a=seeds[0];b=seeds[1];seeds+=[a[:3]+a[3:7]+b[7:],a[:3]+b[3:7]+a[7:]]
    fits=[]
    for seed in seeds:
     v=np.array([np.clip(a,l,h) for a,(l,h) in zip(seed,bounds)]);r=minimize(obj,v,jac=True,method="L-BFGS-B",bounds=bounds,options={"maxiter":140,"ftol":1e-11,"gtol":1e-5});fits.append(r)
    b=min(fits,key=lambda u:u.fun);p,q,axis=b.x[:3];g,h,*_=geometry(p,q,axis,deg);g2,h2,*_=geometry(p,q,axis,-deg);scores.append(dict(deg=deg,score=float(-b.fun),gx1=float(g),gx2=float(g2),gy1=float(h),gy2=float(h2),par=b.x.tolist(),success=bool(b.success)))
   field=names[j][6];row=dict(iv=iv,respen=respen,field=field,candidates=scores);fields.append(row);out.append(row);print(iv,respen,field,[(s["deg"],round(s["score"],2)) for s in scores],flush=True)
  poss=[]
  for perm in itertools.permutations((3,6,9)):
   for signs in itertools.product((-1,1),repeat=3):
    vals=tuple(a*b for a,b in zip(perm,signs));sc=sum(next(c["score"] for c in r["candidates"] if c["deg"]==v) for r,v in zip(fields,vals));poss.append((sc,vals))
  print("TOP",iv,respen,sorted(poss,reverse=True)[:6],flush=True);json.dump(out,open("weighted_exact.json","w"),indent=2)
