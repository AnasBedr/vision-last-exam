import numpy as np,json
from PIL import Image
from scipy.ndimage import gaussian_filter,shift
from scipy.signal import fftconvolve
from scipy.signal.windows import tukey
from scipy.fft import fft2
from pathlib import Path
N=736;pixel=2.1; coords=[(y,x) for y in [1280,3712] for x in [128,1152,2176,3200]]
S=np.linspace(0,.0565,601);s=(S[:-1]+S[1:])/2;ns=len(s);na=6
off={"a":(-120,304),"b":(108,-564),"c":(4,232)}
groups=[]
for f,(dy,dx) in off.items():
 imgs=[np.array(Image.open(f"field_{f}_0{i}.png"),float) for i in [1,2]]
 raw=[[im[(i//4)*N:(i//4+1)*N,(i%4)*N:(i%4+1)*N] for i in range(8)]for im in imgs]
 buffs=[[gaussian_filter(u,3)-gaussian_filter(u,21) for u in tiles]for tiles in raw]
 data=[]
 for i,(yy,xx) in enumerate(coords):
  for j,(yv,xv) in enumerate(coords):
   ly=max(yy,yv+dy);uy=min(yy+N,yv+dy+N);lx=max(xx,xv+dx);ux=min(xx+N,xv+dx+N)
   if uy-ly<170 or ux-lx<130:continue
   # leave room for local registration correction; after matching retain overlap core.
   margin=16;ly+=margin;uy-=margin;lx+=margin;ux-=margin
   if uy-ly<128 or ux-lx<90:continue
   # split along y if wide enough? use full common rectangle for largest frequency resolution.
   patch1=buffs[0][i][ly-yy:uy-yy,lx-xx:ux-xx]
   patch2=buffs[1][j][ly-yv-dy-margin:uy-yv-dy+margin,lx-xv-dx-margin:ux-xv-dx+margin]
   # normalized crosscorr using local mean/cov; template patch shape, candidate shifts
   a=patch1-patch1.mean();a=np.clip(a,-40,40)
   b=np.clip(patch2,-40,40)
   dot=fftconvolve(b,a[::-1,::-1],mode="valid")
   one=np.ones(a.shape)
   sb=fftconvolve(b,one,mode="valid");sb2=fftconvolve(b*b,one,mode="valid")
   norm=np.sqrt(np.maximum((sb2-sb*sb/a.size)*(a*a).sum(),1e-9))
   r=dot/norm
   p=np.unravel_index(np.argmax(r),r.shape);reg=float(r[p])
   ry=int(p[0])-margin;rx=int(p[1])-margin
   u=raw[0][i][ly-yy:uy-yy,lx-xx:ux-xx]
   v=raw[1][j][ly-yv-dy+ry:uy-yv-dy+ry,lx-xv-dx+rx:ux-xv-dx+rx]
   h,w=u.shape;assert v.shape==u.shape
   win=np.outer(tukey(h,.6),tukey(w,.6));w2=win**2
   F=fft2((u-(u*w2).sum()/w2.sum())*win);G=fft2((v-(v*w2).sum()/w2.sum())*win)
   fy=np.fft.fftfreq(h,d=pixel);fx=np.fft.fftfreq(w,d=pixel);fx,fy=np.meshgrid(fx,fy)
   rr=fx*fx+fy*fy;th=np.arctan2(fy,fx)%np.pi
   ix=np.digitize(rr,S)-1;jx=np.minimum(na-1,(th/np.pi*na).astype(int))
   ok=(ix>=0)&(ix<ns);ind=(jx*ns+ix)[ok]
   count=np.bincount(ind,minlength=ns*na).reshape(na,ns)
   powers=[np.abs(F)**2,np.abs(G)**2,np.real(F*np.conj(G))]
   spec=np.array([np.bincount(ind,k[ok],minlength=ns*na).reshape(na,ns)/np.maximum(count,1)for k in powers])
   print(f,i,j,u.shape,"local shift",ry,rx,"reg",round(reg,3),flush=True)
   data.append(dict(i=i,j=j,x=(lx+ux-1)/2,y=(ly+uy-1)/2,shift=[ry,rx],reg=reg,count=count,spec=spec))
 groups.append(data)
 np.savez_compressed(f"matched_{f}.npz",s=s,count=[x["count"] for x in data],P=[x["spec"] for x in data],xy=[[2.1*(x["x"]-2045.5),2.1*(x["y"]-2879.5)] for x in data],reg=[x["reg"] for x in data],idx=[[x["i"],x["j"]] for x in data])
