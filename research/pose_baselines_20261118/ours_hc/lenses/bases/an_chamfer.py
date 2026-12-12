import lib, numpy as np
from scipy.spatial.distance import cdist
A=lib.load_trace('val','base'); P={u:[a['polyline'] for a in v] for u,v in A.items()}
R=lib.rows_by_uid('val')
nb=10; acc={k:np.zeros((2,nb)) for k in ['good','mid']}; cnt={k:0 for k in acc}
contrib={k:[] for k in acc}
for u,r in R.items():
    gt=[np.asarray(g,float) for g in r['arms_gt']]; dec=[np.asarray(d,float) for d in P[u]]
    for i,j,c in lib.match_pairs(dec,gt):
        k='good' if c<=4 else 'mid'
        dd=lib._resample_polyline(dec[i],spacing=2.0); g=gt[j]
        D=cdist(dd,g); a=D.min(1); b=D.min(0)
        fa=np.linspace(0,1,len(a)); fb=np.linspace(0,1,len(b))
        for side,(v,f) in enumerate([(a,fa),(b,fb)]):
            idx=np.minimum((f*nb).astype(int),nb-1)
            acc[k][side]+=np.bincount(idx,weights=v,minlength=nb)/len(v)*0.5
        cnt[k]+=1
for k in acc:
    print(k,cnt[k],'cost contribution per decile (pred->gt | gt->pred), base first')
    print(' pred->gt', (acc[k][0]/cnt[k]).round(3), (acc[k][0]/cnt[k]).sum().round(2))
    print(' gt->pred', (acc[k][1]/cnt[k]).round(3), (acc[k][1]/cnt[k]).sum().round(2))
