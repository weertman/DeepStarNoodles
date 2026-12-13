import json,sys,os,numpy as np
os.chdir('$CAMPAIGN/ours_hc/temporal/verify_ens_vote')
sys.path.insert(0,'../harness')
from common import match_arms
lab=[json.loads(l) for l in open('../harness/pseudo/labels.jsonl')]
folds=json.load(open('../cand_ens_vote/folds.json'))['fold']
P={'h9':json.load(open('../harness/cache/h9/pseudo_preds.json')),'ens':json.load(open('results/ens_vote/preds_pseudo.json')),
   'stack':json.load(open('results/ens_vote_byte_hyst_lo01/preds_pseudo.json')),'bh':json.load(open('../cand_ens_vote/results/byte_hyst_ref_lo01/preds_pseudo.json'))}
ar=lambda x:x['arms'] if isinstance(x,dict) else x
B=[r for r in lab if folds[r['seq']]=='B']; grp=np.array([r['split_group_id'] for r in B])
C={}
for k,p in P.items():
  for tol in (8.0,4.0):
    C[k,tol]=np.array([[m['tp'],m['fp'],m['fn']] for r in B for m in [match_arms([np.asarray(d,np.float32) for d in ar(p[r['uid']])],[np.asarray(g,np.float32) for g in r['arms_gt']],tol)]],float)
ug=np.unique(grp); idx={g:np.flatnonzero(grp==g) for g in ug}; rng=np.random.default_rng(1)
f1=lambda c:(lambda s:2*s[0]/(2*s[0]+s[1]+s[2]))(c.sum(0))
bs=[np.concatenate([idx[g] for g in rng.choice(ug,len(ug))]) for _ in range(1000)]
res={}
for a,b in (('ens','h9'),('stack','h9'),('stack','bh')):
  for tol in (8.0,4.0):
    d=[f1(C[a,tol][i])-f1(C[b,tol][i]) for i in bs]
    res[f'{a}-{b}@{int(tol)}']=[round(f1(C[a,tol])-f1(C[b,tol]),4),round(np.percentile(d,2.5),4),round(np.percentile(d,97.5),4)]
res['n_groups']=len(ug); res['n_frames']=len(B)
print(res); json.dump(res,open('foldb_boot.json','w'),indent=1)
