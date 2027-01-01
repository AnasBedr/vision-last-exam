import numpy as np,json,itertools
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import differential_evolution
L=.0197;Cs=2.7e7;rows=[]
# mean-defocus/astig priors from independent full-aperture broad radial/sector fits
r=json.load(open("broadfits.json"))
pri=np.median(np.array([v["pars"] for v in r if v["mode"]=="angular"]),axis=0)
print("FULL PRIORS",pri,flush=True)
for ql,qh,env,phase,filtering in [(.022,.105,.065,.14,False),(.028,.11,.075,.14,False),(.03,.12,.08,.14,True),(.034,.14,.09,.14,True),(.028,.12,.07,0.,True)]:
 fs=[]
 for ni,f in enumerate("abc"):
  d=np.load(f"matched_{f}.npz");P=d["P"];cnt=d["count"];s=d["s"];q=np.sqrt(s);x,y=d["xy"].T;reg=d["reg"]
  # Angular sectors near the tilt axis weighted as more robust against depth parallax
  cx=(np.arange(6)+.5)*np.pi/6
  cos2=np.cos(2*cx);sin2=np.sin(2*cx)
  weight_ang=.3+.7*np.sin(cx)**4
  mask=(q>=ql)&(q<=qh)
  C=cnt
  base=gaussian_filter1d(P[:,:2]*C[:,None],10,axis=-1)/np.maximum(gaussian_filter1d(C.astype(float),10,axis=-1)[:,None],1e-8)
  obs=P[:,2]/np.sqrt(np.maximum(base.prod(1),1))
  def white(v):
   if filtering:
    mu=gaussian_filter1d(v*C,12,axis=-1)/np.maximum(gaussian_filter1d(C.astype(float),12,axis=-1),1e-8)
    v=v-mu
   return v[...,mask]
  W=white(obs)*np.sqrt(C[...,mask])
  W/=np.linalg.norm(W,axis=-1,keepdims=True)+1e-9
  wi=weight_ang[None,:]*(.25+.75*reg[:,None]/max(reg))
  cyc=s*L;corrphase=.5*Cs*L**3*s*s
  A1,A2=pri[ni*2],pri[ni*2+1]
  # coordinate x,y referenced to field01; global offset absorbed in separate focus intercept
  def obj(p,m):
   z1=p[0]+np.tan(np.deg2rad(p[2]+m))*x+p[3]*y
   z2=p[1]+np.tan(np.deg2rad(p[2]-m))*x+p[4]*y
   z1=z1[:,None]+A1[3]*cos2[None,:]+A1[4]*sin2[None,:]
   z2=z2[:,None]+A2[3]*cos2[None,:]+A2[4]*sin2[None,:]
   a=np.pi*(z1[...,None]*cyc-corrphase)+phase/2
   b=np.pi*(z2[...,None]*cyc-corrphase)+phase/2
   T=white(np.sin(a)*np.sin(b)*np.exp(-(q/env)**2))*np.sqrt(C[...,mask])
   T/=np.linalg.norm(T,axis=-1,keepdims=True)+1e-9
   return -np.sum(wi*(T*W).sum(-1))/np.sum(wi)
  fits={}
  for m in [-9,-6,-3,3,6,9]:
   bounds=[(A1[0]-1300,A1[0]+1300),(A2[0]-1300,A2[0]+1300),(-12,12),(-.25,.25),(-.25,.25)]
   r0=differential_evolution(lambda p:obj(p,m),bounds,seed=53,popsize=12,maxiter=110,tol=1e-4)
   fits[m]={"score":-r0.fun,"pars":r0.x.tolist()}
  print("CROSS",ql,qh,filtering,f,sorted([(m,round(fits[m]["score"],5))for m in fits],key=lambda v:-v[1]),flush=True)
  fs.append(fits)
 rank=sorted([(sum(fs[k][m]["score"] for k,m in enumerate(perm)),perm)for perm in itertools.product([-9,-6,-3,3,6,9],repeat=3)if len(set(abs(m)for m in perm))==3],reverse=True)
 print("CROSSRANK",ql,qh,filtering,[(round(v,6),p)for v,p in rank[:5]],flush=True)
 rows.append(dict(case=[ql,qh,env,phase,filtering],fits=fs,rank=rank))
 with open("crossfit.json","w")as ff:json.dump(rows,ff)
