import numpy as np,json,itertools
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import differential_evolution
L=.0197;Cs=2.7e7
Z=np.arange(9500,55001,25)
# relative global translation from image matching
T=np.asarray([[304,-120],[-564,108],[232,4]],float)*2.1
pri0=json.load(open("broadfits.json"))
sg=[]
results=[]
for n in [736,512]:
 d=np.load(f"power{n}.npz");P=d["P"].astype(float);cnt0=d["count"];s=d["s"];q=np.sqrt(s);X,Y=d["xy"].T
 for mode in ["radial","angular"]:
  cnt=cnt0 if mode=="angular" else cnt0.sum(0,keepdims=True)
  W0=P if mode=="angular" else (P*cnt0).sum(-2,keepdims=True)/np.maximum(cnt,1)
  na=len(cnt);ang=(np.arange(na)+.5)*np.pi/na
  A=np.cos(2*ang) if na>1 else np.zeros(1);B=np.sin(2*ang) if na>1 else np.zeros(1)
  ii,jj=np.meshgrid(np.arange(len(X)),np.arange(na),indexing="ij")
  for case,(ql,qh,env) in enumerate([(.028,.14,.09),(.035,.17,.12),(.04,.19,.12)]):
   mask=(q>=ql)&(q<=qh)
   smooth=gaussian_filter1d(W0*cnt,9,axis=-1)/np.maximum(gaussian_filter1d(cnt.astype(float),9,axis=-1),1e-6)
   W=(W0/np.maximum(smooth,1)-1)[...,mask]*np.sqrt(cnt[:,mask])
   phi=2*np.pi*(L*Z[:,None]*s-.5*Cs*L**3*s*s)+.14
   C=-np.cos(phi);cs=[]
   for k in range(na):
    B0=gaussian_filter1d(C*cnt[k],9,axis=-1)/np.maximum(gaussian_filter1d(cnt[k].astype(float),9,axis=-1),1e-6)
    c=(C-B0)[:,mask]*np.exp(-(q[mask]/env)**2)*np.sqrt(cnt[k,mask])
    c/=np.linalg.norm(c,axis=-1,keepdims=True)+1e-10
    cs.append((W[:,:,k,:]@c.T)/(np.linalg.norm(W[:,:,k,:],axis=-1,keepdims=True)+1e-10))
   corr=np.array(cs).transpose(1,2,0,3)
   def val(i,z):
    iz=np.clip((z-Z[0])/25,0,len(Z)-1-1e-8);ix=iz.astype(int)
    return (corr[i,ii,jj,ix]*(1-iz+ix)+corr[i,ii,jj,ix+1]*(iz-ix)).mean()
   candidates=[]
   for curvature in [False,True]:
    ff=[]
    for f in range(3):
     i=2*f
     # put patches into common coordinates centered near field midpoint. translations for second view.
     x1=X-T[f,0]/2;y1=Y-T[f,1]/2;x2=X+T[f,0]/2;y2=Y+T[f,1]/2
     # curvature in Angstrom across whole field, separately nonlinearity allowed in x and xy and y^2. y has only 2 rows.
     As=np.median(np.array([r["pars"][i] for r in pri0 if r["mode"]==mode]),axis=0)
     Bs=np.median(np.array([r["pars"][i+1] for r in pri0 if r["mode"]==mode]),axis=0)
     def objective(p,m):
      z01,z02,psi,dy,axis=p[:5];cur=p[5:7] if curvature else (0.,0.)
      # near-normal orientation: shared mean slope, tilt plus optional common quadratic. exact tangents with shared x pretilt.
      theta=np.radians(m);a=np.radians(axis);zp=np.tan(np.radians(psi)+theta);zm=np.tan(np.radians(psi)-theta)
      d1=zp*np.cos(a);d2=zm*np.cos(a);e1=dy+zp*np.sin(a);e2=dy+zm*np.sin(a)
      # Curvature relative to common registered coordinate
      u1=cur[0]*(x1/3500)**2+cur[1]*(x1*y1/3500**2)
      u2=cur[0]*(x2/3500)**2+cur[1]*(x2*y2/3500**2)
      z1=(z01+d1*x1+e1*y1+u1)[:,None]
      z2=(z02+d2*x2+e2*y2+u2)[:,None]
      if na>1:
       b=7 if curvature else 5
       z1=z1+p[b]*A[None,:]+p[b+1]*B[None,:]
       z2=z2+p[b+2]*A[None,:]+p[b+3]*B[None,:]
      penalty=.0008*((cur[0]/1000)**2+(cur[1]/1000)**2)
      return -(val(i,z1)+val(i+1,z2)-penalty)
     fit={}
     for m in [-9,-6,-3,3,6,9]:
      psi=np.rad2deg(np.arctan((As[1]+Bs[1])/2))
      bounds=[(As[0]-1800,As[0]+1800),(Bs[0]-1800,Bs[0]+1800),(-15,15),(-.25,.25),(-5,5)]
      p0=[As[0],Bs[0],psi,(As[2]+Bs[2])/2,0.]
      if curvature:bounds += [(-1400,1400)]*2;p0+=[0.,0.]
      if na>1:bounds += [(-2200,2200)]*4;p0+=list(As[3:5])+list(Bs[3:5])
      r=differential_evolution(lambda p:objective(p,m),bounds,seed=85,x0=p0,popsize=12,maxiter=170,tol=5e-5)
      fit[m]={"score":-r.fun,"params":r.x.tolist()}
     ff.append(fit)
    rank=sorted([(sum(ff[k][m]["score"] for k,m in enumerate(perm)),perm)for perm in itertools.product([-9,-6,-3,3,6,9],repeat=3)if len(set(abs(m)for m in perm))==3],reverse=True)
    print("SURFACE",n,mode,case,curvature,[(round(v,7),p)for v,p in rank[:5]],flush=True)
    results.append(dict(n=n,mode=mode,case=case,curvature=curvature,fits=ff,rank=rank))
    with open("surfacefit.json","w") as ff:json.dump(results,ff)
