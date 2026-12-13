import json,sys,numpy as np
sys.path.insert(0,'../harness')
from common import clip_frames, load_arms, CACHE, chamfer, resample
out={}
for clip in ('flip_i2','sleepy_t04A'):
  fr=clip_frames(clip)
  M={'H9':CACHE/'h9'/'clips'/f'{clip}.json','D4':CACHE/'d4'/'clips'/f'{clip}.json','ens':f'results/ens_vote/preds_clips/{clip}.json',
     'stack':f'results/ens_vote_byte_hyst_lo01/preds_clips/{clip}.json','bh':f'../cand_ens_vote/results/byte_hyst_ref_lo01/preds_clips/{clip}.json'}
  for k,p in M.items():
    m=json.load(open(p)); nd=0; fd=0; tot=0
    for f in fr:
      A=[resample(np.asarray(a,float),2.0) for a in load_arms(m[f['uid']])]; tot+=len(A)
      c=sum(1 for i in range(len(A)) for j in range(i+1,len(A)) if chamfer(A[i],A[j])<=8.0)
      nd+=c; fd+=c>0
    out[f'{clip}_{k}']=dict(dup_pairs_per100arms=round(100*nd/tot,2),frames_with_dup=fd,n_frames=len(fr))
    print(clip,k,out[f'{clip}_{k}'])
json.dump(out,open('dup_check.json','w'),indent=1)
