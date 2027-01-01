import numpy as np,json,itertools
from scipy.optimize import minimize_scalar
r=json.load(open("broadfits.json"))
# robust median estimates of CTF gradients
pars=[v["pars"] for v in r]
med=np.median(np.array([np.asarray(v)[:,:3] for v in pars]),axis=0)
flow=json.load(open("flow.json"))
rankings=[]
for n in [96,128,160]:
 for thresh in [.1,.15,.2]:
  fits=[]
  ok=True
  for k,f in enumerate("abc"):
   d=[v for v in flow if v["field"]==f and v["n"]==n and v["thresh"]==thresh]
   if not d:ok=False;break
   v=d[0];J=np.eye(2)+np.array([v["fit"][0][0][1:],v["fit"][1][0][1:]])/2000.
   g1=med[k*2,1:3];g2=med[k*2+1,1:3]
   costs={}
   for m in [-9,-6,-3,3,6,9]:
    dlt=np.deg2rad(2*m)
    def calc(a):
     a=np.deg2rad(a);u=np.array([np.cos(a),np.sin(a)])
     # local plane derivative recovered from projected coordinate affine map
     v=((u@(J-np.eye(2)))-(np.cos(dlt)-1)*u)/np.sin(dlt)
     Jp=np.eye(2)+(np.cos(dlt)-1)*np.outer(u,u)+np.sin(dlt)*np.outer(u,v)
     v2=(-np.sin(dlt)*u+np.cos(dlt)*v)@np.linalg.inv(Jp)
     cost=np.sum((v-g1)**2)+np.sum((v2-g2)**2)
     # penalize residual map shear orthogonal to tilt axis (not physically explained)
     cost+=np.sum((J-Jp)**2)/np.sin(dlt)**2
     return cost,v,v2
    rr=minimize_scalar(lambda a:calc(a)[0],bounds=(-5,5),method="bounded")
    cost,v1,v2=calc(rr.x);costs[m]={"cost":float(cost),"a":float(rr.x),"g1":v1.tolist(),"g2":v2.tolist()}
   fits.append(costs)
   print(n,thresh,f,"J",np.round(J,5).tolist(),"ctf",np.round(g1,4).tolist(),np.round(g2,4).tolist(),"geometric",[(m,round(costs[m]["cost"],5))for m in sorted(costs,key=lambda k:costs[k]["cost"])],flush=True)
  if ok:
   ranks=sorted([(sum(fits[k][m]["cost"]for k,m in enumerate(p)),p)for p in itertools.product([-9,-6,-3,3,6,9],repeat=3)if len(set(abs(m)for m in p))==3])
   print("GEOMRANK",n,thresh,[(round(q,5),p)for q,p in ranks[:5]],flush=True)
   rankings.append(dict(n=n,thresh=thresh,fits=fits,ranks=ranks))
with open("geometry.json","w")as ff:json.dump(rankings,ff)
