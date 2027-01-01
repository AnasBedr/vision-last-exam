import numpy as np,json
from scipy.ndimage import gaussian_filter1d
names=["reference_positive",*[f"field_{f}_{i:02d}" for f in "abc" for i in (1,2)]]
F={(r["iv"],r["name"]):r for r in json.load(open("fits.json"))};ang=(np.arange(8)+.5)*np.pi/8;ca=np.cos(2*ang);sa=np.sin(2*ang)
for iv,M,fi in ((11,736,0),(12,512,4)):
 z=np.load(f"spec_normal_{M}.npz");raw=z["raw"];cent=z["cent"];counts=z["counts"];x,y=z["coords"].T;x=x-x.mean();y=y-y.mean();nt=len(x);D=np.arange(0,120001,100);phase=2*np.pi*.0197*D[:,None]*cent[None,:]-np.pi*2.7e7*.0197**3*cent[None,:]**2;C=-np.cos(phase+.14);S=np.sin(phase+.14)
 bg=gaussian_filter1d(raw,20 if M==736 else 16,axis=-1);r=raw/np.maximum(bg,1e-7)-1
 # Estimate smooth modulation/noise envelope from the OTHER fields (and reference), not the target pair.
 models=[]
 for n in names:
  d,g,h,A,B,phi=F[fi,n]["params"];dd=d+g*x[:,None]+h*y[:,None]+A*ca+B*sa;model=-np.cos(2*np.pi*.0197*dd[:,:,None]*cent[None,None,:]-np.pi*2.7e7*.0197**3*cent[None,None,:]**2+.14+phi);models.append(model)
 models=np.array(models);co=np.empty((7,nt,8,len(D)),np.float32);si=co.copy();envs=[]
 for field_indices in ((0,), (1,2),(3,4),(5,6)):
  other=[j for j in range(7) if j not in field_indices]
  num=np.sum(r[other]*models[other]*counts,axis=(0,1,2));den=np.sum(models[other]**2*counts,axis=(0,1,2));env=gaussian_filter1d(num/np.maximum(den,1e-7),13);noise=np.median(abs(r[other]-np.median(r[other],axis=(0,1),keepdims=True))*np.sqrt(counts),axis=(0,1,2));noise=gaussian_filter1d(noise,13);noise=np.clip(noise,.4,3)
  # exclude strong low-frequency morphology. Cap excessive spectral amplitudes.
  mask=(cent>=.03**2)&(cent<=.20**2);peak=np.percentile(env[mask],85);env=np.clip(env,max(0.0005,.08*peak),max(.001,peak*1.5));env=env/max(.001,peak)*mask;weights=counts*env/noise**2;normc=np.sqrt(np.einsum("db,sb->sd",C*C,counts*env**2/noise**2));norms=np.sqrt(np.einsum("db,sb->sd",S*S,counts*env**2/noise**2))
  for j in field_indices:
   co[j]=np.einsum("db,tsb,sb->tsd",C,r[j],weights,optimize=True)/np.maximum(normc,1e-8);si[j]=np.einsum("db,tsb,sb->tsd",S,r[j],weights,optimize=True)/np.maximum(norms,1e-8)
  envs.append(env.tolist())
 co=gaussian_filter1d(co,1.2,axis=-1);si=gaussian_filter1d(si,1.2,axis=-1);np.savez_compressed(f"corr_{iv}.npz",co=co,si=si,x=x,y=y);json.dump(dict(cent=cent.tolist(),envs=envs),open(f"weighted_{iv}.json","w"));print(iv,"done",flush=True)
