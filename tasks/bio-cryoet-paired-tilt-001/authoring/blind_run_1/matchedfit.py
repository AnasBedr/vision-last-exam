import numpy as np,json,itertools
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import differential_evolution,minimize
Z=np.arange(6500,65001,25);L=.0197;Cs=2.7e7
allrows=[]
for ql,qh,env,phase in [(.025,.105,.076,.14),(.03,.14,.092,.14),(.035,.17,.115,.14),(.03,.14,.092,0.),(.04,.19,.12,.14)]:
 fits=[]
 for f in "abc":
  d=np.load(f"matched_{f}.npz");P=d["P"][:,:2];cnt=d["count"];s=d["s"];q=np.sqrt(s);x,y=d["xy"].T;reg=d["reg"]
  # sum over angular sectors for high sample counts and avoid interpreting angular signal from narrow strips
  R=(P*cnt[:,None]).sum(-2)/np.maximum(cnt.sum(-2)[:,None,:],1)
  cnt=cnt.sum(-2)
  mask=(q>=ql)&(q<=qh)
  noise=gaussian_filter1d(R*cnt[:,None,:],9,axis=-1)/np.maximum(gaussian_filter1d(cnt.astype(float),9,axis=-1)[:,None,:],1e-6)
  w=(R/np.maximum(noise,1)-1)[...,mask]*np.sqrt(cnt[:,None,mask])
  T=-np.cos(2*np.pi*(L*Z[:,None]*s-.5*Cs*L**3*s*s)+phase)
  corr=[]
  for j in range(len(x)):
   base=gaussian_filter1d(T*cnt[j],9,axis=-1)/np.maximum(gaussian_filter1d(cnt[j].astype(float),9,axis=-1),1e-6)
   b=(T-base)[:,mask]*np.exp(-(q[mask]/env)**2)*np.sqrt(cnt[j,mask])
   b/=np.linalg.norm(b,axis=-1,keepdims=True)+1e-9
   c=(w[j]@b.T)/(np.linalg.norm(w[j],axis=-1,keepdims=True)+1e-9)
   corr.append(c)
  corr=np.array(corr)
  j=np.arange(len(x))
  # each overlap matched patch a common sample plane shape perturbation; fit predicted defocus difference
  # z_i = z0_i + slope_i*x + dy_i*y + shared local residual
  def traces(i,z):
   iz=np.clip((z-Z[0])/25,0,len(Z)-1-1e-8);ix=iz.astype(int)
   return corr[j[:,None] if ix.ndim>1 else j,i,ix]*(1-iz+ix)+corr[j[:,None] if ix.ndim>1 else j,i,ix+1]*(iz-ix)
  pars=[]
  if f=="a":bounds0=[(36000,48000),(-.30,.30),(-.25,.25)]
  elif f=="b":bounds0=[(10000,29000),(-.55,.55),(-.25,.25)]
  else:bounds0=[(20000,33000),(-.3,.3),(-.25,.25)]
  for i in range(2):
   r=differential_evolution(lambda p:-traces(i,p[0]+p[1]*x+p[2]*y).mean(),bounds0,seed=51,popsize=18,maxiter=200,tol=5e-5)
   pars.append(r.x)
  alpha=[np.rad2deg(np.arctan(p[1])) for p in pars]
  print("INDEPENDENT matched",ql,qh,f,"pars",np.round(pars,3).tolist(), "angles",np.round(alpha,4).tolist(),"diff",round((alpha[0]-alpha[1])/2,3),flush=True)
  # optimize with nominal paired angle plus shared pretilt. shared residual u_j profiled within ±500 A with regularization.
  res={}
  for urange in [0,400]:
   u=np.arange(-urange,urange+1,100) if urange else np.zeros(1)
   penalty=.012*(u/400)**2
   for m in [-9,-6,-3,3,6,9]:
    def objective(p):
     z1=p[0]+np.tan(np.deg2rad(p[2]+m))*x+p[3]*y
     z2=p[1]+np.tan(np.deg2rad(p[2]-m))*x+p[4]*y
     score=traces(0,z1[:,None]+u)+traces(1,z2[:,None]+u)-penalty
     # return average equal weight; alternate per-reg weight not needed
     return -score.max(axis=1).mean()
    p0=[pars[0][0],pars[1][0],np.clip(np.mean(alpha),-12,12),pars[0][2],pars[1][2]]
    b=[(pars[0][0]-1800,pars[0][0]+1800),(pars[1][0]-1800,pars[1][0]+1800),(-12,12),(-.25,.25),(-.25,.25)]
    r=differential_evolution(objective,b,x0=p0,seed=21,popsize=16,maxiter=180,tol=5e-5)
    res[str(urange)+":"+str(m)]=dict(score=-r.fun,pars=r.x.tolist())
   print("MRESULT",ql,qh,f,urange,sorted([(m,round(res[str(urange)+":"+str(m)]["score"],6))for m in [-9,-6,-3,3,6,9]],key=lambda a:-a[1]),flush=True)
  fits.append(res)
 for urange in [0,400]:
  rank=sorted([(sum(fits[k][str(urange)+":"+str(m)]["score"] for k,m in enumerate(perm)),perm)for perm in itertools.product([-9,-6,-3,3,6,9],repeat=3)if len(set(abs(m)for m in perm))==3],reverse=True)
  print("MATCHRANK",ql,qh,urange,[(round(a,7),p)for a,p in rank[:5]],flush=True)
 allrows.append(dict(ql=ql,qh=qh,env=env,phase=phase,fits=fits))
 with open("matchedfit.json","w") as ff:json.dump(allrows,ff)
