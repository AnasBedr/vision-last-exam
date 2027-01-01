import numpy as np
from scipy.ndimage import gaussian_filter1d
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig,axs=plt.subplots(3,8,figsize=(21,9))
for n,f in enumerate("abc"):
 d=np.load(f"matched_{f}.npz");w=d["count"];p=d["P"];s=d["s"];q=np.sqrt(s)
 # use radial and y-directed sectors (2 and 3 of six)
 for j,ax in enumerate(axs[n]):
  if j>=len(p):continue
  for k,label in [(np.arange(6),"all"),(np.array([2,3]),"y")]:
   count=w[j,k].sum(0)
   R=(p[j][:,k,:]*w[j,k]).sum(1)/np.maximum(count,1)
   base=gaussian_filter1d(R[:2]*count,8,axis=-1)/np.maximum(gaussian_filter1d(count.astype(float),8),1e-8)
   z=R[2]/np.sqrt(np.maximum(base.prod(0),1))
   sm=gaussian_filter1d(z*count,2)/np.maximum(gaussian_filter1d(count.astype(float),2),1e-6)
   ax.plot(q,sm,label=label)
  ax.set_xlim(.015,.13);ax.set_ylim(-.3,.8);ax.set_title(f"{f}{j} r={d['reg'][j]:.2f}",fontsize=9)
fig.tight_layout();fig.savefig("crossplot.png",dpi=100)
