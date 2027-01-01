"""Check coarse visual features and non-target metadata; never use the CTF gradient."""
import argparse,itertools,json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
N=736
names=['reference_positive']+[f'field_{f}_{i:02d}' for f in 'abc' for i in (1,2)]
candidates=[]
for mags in itertools.permutations([3,6,9]):
    for signs in itertools.product([-1,1],repeat=3):
        v=[]
        for m,s in zip(mags,signs):v.extend([m*s,-m*s])
        candidates.append(tuple(v))
pairs=np.triu_indices(7,k=1)

def features(imgs):
    t=imgs.reshape(7,2,N,4,N).transpose(0,1,3,2,4).reshape(7,8,N,N)
    yield 'histogram_quantiles',np.quantile(imgs.reshape(7,-1),np.linspace(.01,.99,33),axis=1).T
    yield 'mean_standard_deviation',np.array([[i.mean(),i.std()] for i in imgs])
    yield 'tile_mean_standard_deviation',np.concatenate([t.mean((2,3)),t.std((2,3))],axis=1)
    for sigma in (0,2,8,20):
        v=np.array([[gaussian_filter(x,sigma) if sigma else x for x in im]for im in t])
        yield f'pixel_sigma{sigma}',v[:,:,::16,::16].reshape(7,-1)
    x=np.fft.fftfreq(N,2.1);Y,X=np.meshgrid(x,x);rb=np.floor(np.hypot(X,Y)*N*2.1+.5).astype(int);m=rb<N//2;w=np.outer(np.hanning(N),np.hanning(N));fr=np.arange(N//2)/(N*2.1)
    P=[]
    for im in t:
        ps=[]
        for a in im:
            z=np.abs(np.fft.fft2((a-a.mean())*w))**2
            ps.append(np.bincount(rb[m],weights=z[m],minlength=N//2)/np.maximum(1,np.bincount(rb[m],minlength=N//2)))
        P.append(np.log(np.maximum(1e-10,np.mean(ps,axis=0))))
    P=np.array(P)
    from scipy.ndimage import gaussian_filter1d
    for lo,hi in ((.025,.065),(.065,.10),(.10,.15),(.15,.20),(.025,.10),(.025,.20)):
        for whiten in (False,True):
            A=P-gaussian_filter1d(P,7,axis=1) if whiten else P
            yield f'global_radial_{lo}_{hi}_whiten{whiten}',A[:,(fr>=lo)&(fr<hi)]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--assets',type=Path,required=True);ap.add_argument('--gt',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    expected=json.loads(a.gt.read_text())['tilt_angles_deg'];true=tuple(expected[n] for n in names[1:])
    img=np.array([np.asarray(Image.open(a.assets/f'{n}.png'),dtype=np.float32) for n in names])
    def result(label, v, margin=None):
        return {'baseline':label,'assignment':list(v),'correct':sum(x==y for x,y in zip(v,true)),'reward':int(v==true),'margin':margin}
    results=[result('text_only_fixed',candidates[0])]
    constants=[]
    for label,F in itertools.chain([('PNG_bytes',np.array([(a.assets/f'{n}.png').stat().st_size for n in names],float)[:,None])],features(img)):
        if np.max(np.ptp(F,axis=0)) <1e-8:constants.append(label);continue
        S=(F-F.mean(0))/np.maximum(F.std(0),1e-9)
        for metric in ('euclidean','correlation'):
            if S.shape[1]<2 and metric=='correlation':continue
            d=pdist(S,metric)
            if not np.isfinite(d).all() or np.std(d)==0:continue
            vals=[]
            for perm in candidates:
                angle=np.array([30,*perm]);ad=np.abs(angle[:,None]-angle[None,:])[pairs]
                vals.append((float(spearmanr(d,ad).statistic),perm))
            vals.sort(reverse=True)
            results.append(result(label+'_'+metric,vals[0][1],vals[0][0]-vals[1][0]))
    a.out.write_text(json.dumps({'uniform_random_pass_probability':1/48,'constant_metadata_features':constants,'results':results},indent=2)+'\n')
    print('Number of heuristic configurations',len(results),'passes',sum(r['reward'] for r in results),'highest correct',max(r['correct'] for r in results))
if __name__=='__main__': main()
