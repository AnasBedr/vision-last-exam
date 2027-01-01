import numpy as np,itertools,json,os
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import RegularGridInterpolator
fields='abc';mags=[3,6,9]
angles=np.array(mags)
x=np.tile(np.array([128,1152,2176,3200])+368,2); y=np.repeat(np.array([1280,3712])+368,4)
x=x-x.mean(); y=y-y.mean()
gx=np.arange(-1.4,1.401,.025);gy=np.arange(-.6,.601,.05);D0=np.arange(12000,60001,100)
G,H=np.meshgrid(gx,gy,indexing='ij');flatg=G.ravel();flath=H.ravel()
# Grid over physically plausible local slopes. D0 is nuisance per image.
d0=(D0[None,None,:]+flatg[:,None,None]*x[None,:,None]+flath[:,None,None]*y[None,:,None])/100
ii=d0.astype(np.int32);frac=d0-ii
def scoregrid(z):
 mat=np.zeros((len(flatg),len(D0)))
 for i in range(8):mat+=(1-frac[:,i])*z[i,ii[:,i]]+frac[:,i]*z[i,ii[:,i]+1]
 return mat.max(axis=1).reshape(G.shape)
def cal_score(z):
 out={}
 for sign in (-1,1):
  # orientation hint +30 degrees, unknown handedness; allow broad specimen pretilt (+/-12).
  vals=[]
  for a in np.arange(18,43):
   g=2.1*np.tan(np.radians(sign*a))
   for h in gy:
    I=(D0[None,:]+g*x[:,None]+h*y[:,None])/100;ii=I.astype(int);ff=I-ii
    val=sum(((1-ff[i])*z[i,ii[i]]+ff[i]*z[i,ii[i]+1]) for i in range(8)).max()
    vals.append(val)
  out[sign]=max(vals)
 return out
results=[]
for path in sorted(Path('.').glob('corr_*.npz')):
 a=np.load(path);co=gaussian_filter1d(a['co'],1.5,axis=-1);z=co.sum(axis=2)/np.sqrt(8)
 cal=cal_score(z[0]);sense=max(cal,key=cal.get)
 interps=[]
 for i in range(1,7):
  s=scoregrid(z[i]); s=(s-np.median(s))/max(np.std(s),1e-8)
  interps.append(RegularGridInterpolator((gx,gy),s,bounds_error=False,fill_value=-100.))
 delta=np.arange(-15,15.01,.5); h0=np.arange(-.45,.451,.05);D,H0=np.meshgrid(delta,h0,indexing='ij')
 vc={}
 for ax in [-4.5,0,4.5]:
  pp={}
  for j,f in enumerate(fields):
   obj={}
   for m in mags:
    for sign in (-1,1):
     g1=2.1*np.tan(np.radians(D+sense*sign*m));g2=2.1*np.tan(np.radians(D-sense*sign*m))
     h1=H0 + g1*np.tan(np.radians(ax)); h2=H0 + g2*np.tan(np.radians(ax))
     v=interps[2*j](np.stack([g1,h1],axis=-1))+interps[2*j+1](np.stack([g2,h2],axis=-1))
     obj[(m,sign)]=float(v.max())
   pp[f]=obj
  vc[ax]=pp
 # score for 48 assignments, maximizing shared tilt-axis candidate
 vals={}
 for ms in itertools.permutations(mags):
  for ss in itertools.product((-1,1),repeat=3):
   vals[(ms,ss)]=max(sum(vc[ax][f][m,s] for f,m,s in zip(fields,ms,ss)) for ax in vc)
 rank=sorted(vals.items(),key=lambda k:k[1],reverse=True)
 print(path.name,'sense',sense,'winner',rank[0], 'margin',rank[0][1]-rank[1][1],flush=True)
 results.append((path.name,vals))
keys=list(results[0][1])
a=np.array([[v[k] for k in keys] for _,v in results])
a=(a-a.mean(1,keepdims=True))/np.maximum(a.std(1,keepdims=True),1e-9)
for reducer in (np.mean,np.median):
 val=reducer(a,axis=0);order=np.argsort(val)[::-1];print(reducer.__name__,'winner',keys[order[0]],'margin',val[order[0]]-val[order[1]],'leaveout',[keys[np.argmax(reducer(np.delete(a,i,axis=0),axis=0))] for i in range(len(a))])
json.dump({'keys':[[list(x[0]),list(x[1])] for x in keys], 'standardized_scores':a.tolist(),'variants':[x[0] for x in results]},open('joint-grid-results.json','w'),indent=2)

# The mean is fixed as the primary aggregation, median and leave-one-out are diagnostics.
val=np.mean(a,axis=0)
order=np.argsort(val)[::-1]
if not val[order[0]]>val[order[1]]:raise RuntimeError("tied global score")
ms,ss=keys[order[0]]
answer={}
for f,m,s in zip(fields,ms,ss):
    answer[f"field_{f}_01"]=m*s
    answer[f"field_{f}_02"]=-m*s
(Path(os.environ["VLE_WORKSPACE_DIR"])/"answer.json").write_text(json.dumps({"tilt_angles_deg":answer},indent=2)+"\n")
print(json.dumps({"answer":answer,"mean_margin":float(val[order[0]]-val[order[1]])}))
