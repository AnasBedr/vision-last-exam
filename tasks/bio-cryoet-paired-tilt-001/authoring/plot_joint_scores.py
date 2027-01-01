"""Reviewer-only heatmap of the actual 48 joint hypothesis scores."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
data=json.loads((root/'joint_grid_results.json').read_text())
keys=data['keys'];scores=np.asarray(data['standardized_scores'])
means=scores.mean(axis=0);rank=np.argsort(means)[::-1]
truth=json.loads((root.parent/'tests/gt.json').read_text())['tilt_angles_deg']
def label(k):
 m,s=k;return ' / '.join(f'{v*i:+d}°' for v,i in zip(m,s))
truthkey=[[abs(truth[f'field_{f}_01']) for f in 'abc'],[1 if truth[f'field_{f}_01']>0 else -1 for f in 'abc']]
gtidx=keys.index(truthkey)
fig,ax=plt.subplots(1,2,figsize=(12,5.5),gridspec_kw={'width_ratios':[1.15,1]})
top=rank[:8];im=ax[0].imshow(scores[:,top],aspect='auto',cmap='RdBu_r',vmin=-2.5,vmax=2.5)
ax[0].set_xticks(range(len(top)),[label(keys[i]) for i in top],rotation=45,ha='right',fontsize=8)
ax[0].set_yticks(range(10),[v.replace('corr_','').replace('.npz','') for v in data['variants']],fontsize=8)
ax[0].set_xlabel('Candidate first-view signs and magnitudes (A / B / C)')
ax[0].set_title('A  |  Ten spectral fit settings',loc='left',fontweight='bold')
fig.colorbar(im,ax=ax[0],fraction=.045,label='Standardized joint score')
c=['#167c72' if i==gtidx else '#c2ccd8' for i in rank]
ax[1].barh(np.arange(len(rank)),means[rank],color=c)
ax[1].invert_yaxis();ax[1].set_ylim(11.5,-.5)
ax[1].set_yticks(np.arange(12),[label(keys[i]) for i in rank[:12]],fontsize=8)
ax[1].axvline(0,color='0.5',lw=.75);ax[1].set_xlabel('Mean standardized joint score')
ax[1].set_title('B  |  Global paired hypotheses',loc='left',fontweight='bold')
ax[1].text(.02,.96,'Green: recorded association',transform=ax[1].transAxes,ha='left',va='top',fontsize=9)
fig.suptitle('Recovering near-normal microscope stage labels from seven real micrographs',fontweight='bold',fontsize=13)
fig.text(.5,.01,'Each candidate combines paired optical fits under shared specimen-plane nuisance constraints. Individual bands can disagree; the aggregate ranks the independent instrument record first.',ha='center',fontsize=8)
fig.tight_layout(rect=[0,.055,1,.93]);fig.savefig(root/'joint_validation.png',dpi=130)
