import json, numpy as np
from geom import *
rows=[json.loads(l) for l in open(B/'data/train.jsonl')]
S=[];none=0;res=[];rad=[]
for r in rows:
    if len(r['arms_raw'])<4: continue
    g=crop_geometry(r)
    rad.append(np.median(np.linalg.norm(g['bases']-g['c'],axis=1)))
    res+=list(g['res'])
    for a in g['arms']:
        s=refine_arm(a,g['c'],g['coef'])
        if s is None: none+=1
        else: S.append(s)
S=np.array(S); res=np.abs(np.array(res))
print('n',len(S),'none',none)
print('|shift| pct 50/75/90/95/99', np.percentile(np.abs(S),[50,75,90,95,99]).round(2), 'mean shift', S.mean().round(2))
print('frac |shift|>3', (np.abs(S)>3).mean().round(3), '>5', (np.abs(S)>5).mean().round(3))
print('|radial res| pct', np.percentile(res,[50,75,90,95,99]).round(2))
print('ring radius pct', np.percentile(rad,[5,25,50,75,95]).round(1))
