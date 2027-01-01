"""Map model-free median defocus-gradient pair magnitudes to the three logged candidates."""
import json
from pathlib import Path
import os
import numpy as np

rows=json.loads(Path("plane_fits.json").read_text())
fields='abc'
ids=[f'field_{f}_{i:02d}' for f in fields for i in (1,2)]
views=['reference_positive',*ids]
variants={}
for row in rows:
    key=(row['smooth'],row['sub'],row['lo'],row['hi'])
    variants.setdefault(key,{})[row['view']]=row
if len(variants)!=10 or any(set(s)!=set(views) for s in variants.values()):
    raise RuntimeError('incomplete spectral fit')
def recover(groups, mode='astig'):
    estimates={f:[] for f in fields}; per_view={k:[] for k in views}
    for group in groups:
        slopes={k:(r['gx'] if mode=='astig' else r['radial_top'][0][1]) for k,r in group.items()}
        for k,v in slopes.items(): per_view[k].append(v)
        for f in fields:
            p,q=[slopes[f'field_{f}_{i:02d}'] for i in (1,2)]
            # A common specimen pre-tilt cancels when comparing opposite tilts:
            # [atan(g1 / pixel size) - atan(g2 / pixel size)] / 2.
            estimates[f].append(float(abs(np.degrees(np.arctan(p/2.1))-np.degrees(np.arctan(q/2.1)))/2))
    med={f:float(np.median(v)) for f,v in estimates.items()}
    sign=np.sign(np.median(per_view['reference_positive']))
    if not sign: raise RuntimeError('ambiguous calibration')
    ranking=sorted(fields,key=med.get)
    if len(set(med.values()))!=3:raise RuntimeError('tied magnitude')
    ans={}
    for field,mag in zip(ranking,[3,6,9]):
        k1,k2=[f'field_{field}_{i:02d}' for i in (1,2)]
        s1=np.sign(np.median([a-b for a,b in zip(per_view[k1],per_view[k2])]))
        s2=-s1
        if not s1: raise RuntimeError('ambiguous paired gradient')
        ans[k1]=int(mag*s1*sign);ans[k2]=int(mag*s2*sign)
    return ans,med,estimates,per_view
groups=list(variants.values())
answer,med,estimates,per_view=recover(groups)
radial,*_=recover(groups,mode='radial')
leaveout=[recover([g for i,g in enumerate(groups) if i!=n])[0] for n in range(len(groups))]
print(json.dumps({'astigmatism_refinement':bool(rows[0].get('refined',False)), 'answer':answer,'radial_answer':radial,'median_pair_angles_deg':med,
                  'leave_one_variant_out_count':sum(v==answer for v in leaveout),
                  'variant_count':len(groups),'estimated_pair_angles_deg':estimates},indent=2))
(Path(os.environ['VLE_WORKSPACE_DIR'])/'answer.json').write_text(json.dumps({'tilt_angles_deg':answer},indent=2)+'\n')
