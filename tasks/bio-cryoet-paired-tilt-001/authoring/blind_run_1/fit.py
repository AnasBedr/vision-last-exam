import numpy as np,json,itertools
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import differential_evolution,minimize
L=.0197;Cs=2.7e7
Z=np.arange(18000,54001,20)
allrows=[]
for n in [736,512,400]:
 d=np.load(f"power{n}.npz");P=d["P"].astype(float);count=d["count"];s=d["s"];q=np.sqrt(s);files=d["files"];X,Y=d["xy"].T
 phi=2*np.pi*(L*Z[:,None]*s-0.5*Cs*L**3*s*s)
 # run several deliberately different frequency bands and phase offsets.
 for mode in ["radial","angular"]:
  cnt=count if mode=="angular" else count.sum(0,keepdims=True)
  P0=P if mode=="angular" else (P*count).sum(-2,keepdims=True)/np.maximum(cnt,1)
  na=len(cnt);ang=(np.arange(na)+.5)*np.pi/na
  A=np.cos(2*ang) if na>1 else np.zeros(1)
  B=np.sin(2*ang) if na>1 else np.zeros(1)
  ii,jj=np.meshgrid(np.arange(len(X)),np.arange(na),indexing="ij")
  for case,(ql,qh,env,phase) in enumerate([(.025,.105,.076,.14),(.03,.14,.092,.14),(.035,.17,.115,.14),(.03,.14,.092,0.),(.04,.19,.12,.14)]):
   mask=(q>=ql)&(q<=qh);smooth=9
   noise=gaussian_filter1d(P0*cnt,smooth,axis=-1)/np.maximum(gaussian_filter1d(cnt.astype(float),smooth,axis=-1),1e-6)
   w=(P0/np.maximum(noise,1)-1)[...,mask]*np.sqrt(cnt[:,mask])
   T=-np.cos(phi+phase);cs=[]
   for k in range(na):
    base=gaussian_filter1d(T*cnt[k],smooth,axis=-1)/np.maximum(gaussian_filter1d(cnt[k].astype(float),smooth,axis=-1),1e-6)
    b=(T-base)[:,mask]*np.exp(-(q[mask]/env)**2)*np.sqrt(cnt[k,mask])
    b/=np.linalg.norm(b,axis=-1,keepdims=True)+1e-9
    cs.append((w[:,:,k,:]@b.T)/(np.linalg.norm(w[:,:,k,:],axis=-1,keepdims=True)+1e-9))
   corr=np.array(cs).transpose(1,2,0,3)
   def val(i,p):
    z=p[0]+p[1]*X[:,None]+p[2]*Y[:,None]
    if len(p)>3:z=z+p[3]*A[None,:]+p[4]*B[None,:]
    iz=np.clip((z-Z[0])/20,0,len(Z)-1-1e-8);ix=iz.astype(int)
    return np.mean(corr[i,ii,jj,ix]*(1-iz+ix)+corr[i,ii,jj,ix+1]*(iz-ix),axis=1)
   par=[]
   for i in range(7):
    bounds=[(22000,45000),(-.5,.5) if i<6 else (-1.,1.),(-.25,.25)]
    if na>1:bounds +=[(-2500,2500),(-2500,2500)]
    r=differential_evolution(lambda p:-val(i,p).mean(), bounds,seed=15,popsize=16,maxiter=180,tol=5e-5)
    par.append(r.x.tolist())
   a1=np.rad2deg(np.arctan(np.array(par)[:,1]))
   mag=[(a1[i]-a1[i+1])/2 for i in [0,2,4]]
   print("INDEPENDENT",n,mode,case,np.round(a1,3).tolist(), "PAIR",np.round(mag,3).tolist(),flush=True)
   # pair magnitude/handedness fits: separate y slopes, mean tilt offset common field pretilt, independent astig.
   pair=[]
   for k in range(3):
    i=2*k;pa=par[i];pb=par[i+1]
    fit={}
    for m in [-9,-6,-3,3,6,9]:
     def loss(v):
      p1=[v[0],np.tan(np.radians(v[2]+m)),v[3]]
      p2=[v[1],np.tan(np.radians(v[2]-m)),v[4]]
      if na>1:p1+=list(v[5:7]);p2+=list(v[7:9])
      return -(val(i,p1).mean()+val(i+1,p2).mean())
     p0=[pa[0],pb[0],np.clip((a1[i]+a1[i+1])/2,-14,14),pa[2],pb[2]]
     if na>1:p0+=pa[3:5]+pb[3:5]
     bounds=[(max(22000,pa[0]-2400),min(45000,pa[0]+2400)),(max(22000,pb[0]-2400),min(45000,pb[0]+2400)),(-14,14),(-.25,.25),(-.25,.25)]
     if na>1:bounds+=[(-2500,2500)]*4
     r=differential_evolution(loss,bounds,x0=p0,seed=16,popsize=12,maxiter=150,tol=3e-5)
     fit[m]={"score":-r.fun,"params":r.x.tolist()}
    pair.append(fit)
   ranks=sorted([(sum(pair[k][m]["score"] for k,m in enumerate(perm)),perm)for perm in itertools.product([-9,-6,-3,3,6,9],repeat=3) if len(set(abs(m) for m in perm))==3],reverse=True)
   print("RANK",n,mode,case,[(round(v,7),p)for v,p in ranks[:5]],flush=True)
   allrows.append(dict(n=n,mode=mode,case=case,pars=par,pair=pair,ranks=ranks))
   with open("fits.json","w") as f:json.dump(allrows,f)
