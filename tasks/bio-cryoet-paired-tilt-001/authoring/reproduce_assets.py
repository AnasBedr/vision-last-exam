"""Reproduce delivered PNGs from public experimental Zarr chunks (authoring only).
Requires numpy, numcodecs, Pillow; network is needed here, never in task runtime.
"""
import argparse, concurrent.futures, hashlib, json, time, urllib.request
from pathlib import Path
import numpy as np
from numcodecs import Blosc
from PIL import Image

def sha(p):
    return hashlib.sha256(p).hexdigest()
def download(url, expected):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=75) as r: b=r.read()
            if sha(b)!=expected: raise ValueError(f"Source drift: {url}")
            return b
        except (OSError, ValueError):
            if attempt==4: raise
            time.sleep(2**attempt)
def make_one(label, item, out):
    t=item['tile_generation']; n=t['size']; z=t['z']; ys=t['ys']; xs=t['xs']
    chunks=t['sha256_chunks']
    codec=Blosc(cname='lz4',shuffle=1)
    def get(pair):
        k,h=pair; b=download(item['source_prefix']+k,h)
        return tuple(map(int,k.split('/'))),np.frombuffer(codec.decode(b),dtype='<f4').reshape(1024,1024)
    with concurrent.futures.ThreadPoolExecutor(max_workers=7) as e:
        data=dict(e.map(get,chunks.items()))
    tiles=[]
    for y in ys:
        for x in xs:
            a=np.empty((n,n),np.float32)
            for yy in range(y//1024,(y+n-1)//1024+1):
                for xx in range(x//1024,(x+n-1)//1024+1):
                    r0,r1=max(y,yy*1024),min(y+n,(yy+1)*1024)
                    c0,c1=max(x,xx*1024),min(x+n,(xx+1)*1024)
                    a[r0-y:r1-y,c0-x:c1-x]=data[z,yy,xx][r0-yy*1024:r1-yy*1024,c0-xx*1024:c1-xx*1024]
            tiles.append(a)
    cube=np.array(tiles)
    lo,hi=np.percentile(cube,[.02,99.98])
    if not np.allclose([lo,hi],[t['lo'],t['hi']],rtol=0,atol=1e-9): raise ValueError("Quantile drift")
    cube=np.clip((cube-lo)/(hi-lo)*255,0,255).round().astype(np.uint8)
    a=cube.reshape(len(ys),len(xs),n,n).transpose(0,2,1,3).reshape(len(ys)*n,len(xs)*n)
    seed=int.from_bytes(hashlib.sha256(('histogram-tie-'+label).encode()).digest()[:8],'big')
    order=np.random.default_rng(seed).permutation(a.size)
    ranking=order[np.argsort(a.ravel()[order],kind='stable')]
    b=np.empty(a.size,np.uint8)
    b[ranking]=np.arange(a.size,dtype=np.int64)*256//a.size
    outpath=out/f'{label}.png'
    Image.fromarray(b.reshape(a.shape)).save(outpath,compress_level=0)
    got=sha(outpath.read_bytes())
    if got!=item['sha256_png']: raise ValueError(f"PNG drift {label}: {got}")
    return label,got
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,default=Path(__file__).with_name('provenance.json'))
    p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    doc=json.loads(a.manifest.read_text())
    for run, item in doc['instrument_records'].items():
        for record in ('angle','metadata'):
            download(item[f'{record}_url'],item[f'{record}_sha256'])
    for label,item in doc['image_manifest'].items():
        label, h=make_one(label,item,a.out)
        print(f"VERIFIED {label} {h}",flush=True)
if __name__=='__main__': main()
