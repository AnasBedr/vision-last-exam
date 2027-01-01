import numpy as np,json
from scipy import ndimage,special
from PIL import Image
N=736;q=np.fft.fftfreq(N,2.1);u,v=np.meshgrid(q,q);rr=np.sqrt(u*u+v*v)
win=np.hanning(N)[:,None]*np.hanning(N)[None,:];out=[]
for field in "abc":
 im=[special.ndtri((np.asarray(Image.open(f"field_{field}_{i:02d}.png"),float)+.5)/256) for i in (1,2)]
 for t in range(8):
  tiles=[a[t//4*N:(t//4+1)*N,t%4*N:(t%4+1)*N] for a in im]
  xx=[(ndimage.gaussian_filter(a,1.3)-ndimage.gaussian_filter(a,20))*win for a in tiles]
  F,G=[np.fft.fft2(a) for a in xx];cross=F*G.conj();norm=abs(cross);band=(rr>.003)&(rr<.10);phase=cross/np.maximum(norm,1e-10)*band;P=np.fft.fftshift(np.fft.ifft2(phase).real)
  # phase correlation is only diagnostic; do not classify tilt by shift alone
  sl=P[N//2-180:N//2+181,N//2-180:N//2+181];dy,dx=np.unravel_index(np.argmax(sl),sl.shape);dy-=180;dx-=180
  shifted=ndimage.shift(tiles[1],(dy,dx),order=1,mode="nearest");margin=max(abs(dx),abs(dy))+16
  a=tiles[0][margin:N-margin,margin:N-margin];b=shifted[margin:N-margin,margin:N-margin]
  bp=lambda a:ndimage.gaussian_filter(a,2)-ndimage.gaussian_filter(a,20)
  corr=np.corrcoef(bp(a).ravel(),bp(b).ravel())[0,1]
  out.append(dict(field=field,tile=t,dy=int(dy),dx=int(dx),peak=float(P[dy+N//2,dx+N//2]),corr=float(corr)))
  print(field,t,dy,dx,round(P[dy+N//2,dx+N//2],5),round(corr,3),flush=True)
json.dump(out,open("registration.json","w"),indent=2)
