import numpy as np,json
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve
from scipy.optimize import least_squares
N=736; coords=[(y,x)for y in [1280,3712]for x in [128,1152,2176,3200]]
OFF={"a":(-120,304),"b":(108,-564),"c":(4,232)}
R=[]
for field,(dy,dx) in OFF.items():
 im=[np.array(Image.open(f"field_{field}_0{i}.png"),float)for i in [1,2]]
 buf=[]
 for a in im:
  b=[]
  for i in range(8):
   r,c=divmod(i,4);u=a[r*N:(r+1)*N,c*N:(c+1)*N]
   v=gaussian_filter(u,3)-gaussian_filter(u,20)
   b.append(np.clip(v,-40,40))
  buf.append(b)
 for n in [96,128,160]:
  m=32; h=n//2
  samples=[]
  for i,(yi,xi) in enumerate(coords):
   for j,(yj,xj) in enumerate(coords):
    loX=max(xi+h,xj+dx+h+m);hiX=min(xi+N-h,xj+dx+N-h-m);loY=max(yi+h,yj+dy+h+m);hiY=min(yi+N-h,yj+dy+N-h-m)
    if hiX<loX or hiY<loY:continue
    gx=np.linspace(loX,hiX,max(1,1+(hiX-loX)//int(n*.6))).astype(int)
    gy=np.linspace(loY,hiY,max(1,1+(hiY-loY)//int(n*.6))).astype(int)
    for y in gy:
     for x in gx:
      a=buf[0][i][y-yi-h:y-yi+h,x-xi-h:x-xi+h]
      b=buf[1][j][y-yj-dy-h-m:y-yj-dy+h+m,x-xj-dx-h-m:x-xj-dx+h+m]
      a=a-a.mean()
      uv=fftconvolve(b,a[::-1,::-1],mode="valid")
      one=np.ones(a.shape);su=fftconvolve(b,one,mode="valid");sv=fftconvolve(b*b,one,mode="valid")
      corr=uv/np.sqrt(np.maximum((sv-su*su/a.size)*(a*a).sum(),1e-6))
      ij=np.unravel_index(np.argmax(corr),corr.shape);py,px=ij
      peak=corr[ij]
      cc=corr.copy();cc[max(0,py-5):py+6,max(0,px-5):px+6]=-1
      second=cc.max(); yy=py-m;xx=px-m
      samples.append([x,y,xx,yy,peak,peak-second])
  dat=np.array(samples)
  for thresh in [.1,.15,.2,.25]:
   ok=(dat[:,4]>=thresh)&(dat[:,5]>.015)&(np.max(abs(dat[:,2:4]),axis=1)<31)
   a=dat[ok]
   if len(a)<8:continue
   X=np.column_stack([np.ones(len(a)),(a[:,0]-2046)/2000,(a[:,1]-2880)/2000])
   result=[]
   for k in [2,3]:
    r=least_squares(lambda p:X@p-a[:,k],np.zeros(3),loss="soft_l1",f_scale=3)
    e=X@r.x-a[:,k]
    result.append((r.x.tolist(),float(np.quantile(abs(e),.5)),float(np.quantile(abs(e),.75))))
   print(field,n,thresh,len(a),"mean peak",round(float(a[:,4].mean()),3),"x/y fit",result,flush=True)
   R.append(dict(field=field,n=n,thresh=thresh,num=len(a),fit=result))
with open("flow.json","w") as f:json.dump(R,f)
