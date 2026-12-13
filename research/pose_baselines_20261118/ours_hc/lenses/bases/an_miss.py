import lib, numpy as np, sys
from scipy.spatial.distance import cdist
name=sys.argv[1] if len(sys.argv)>1 else 'base'
A=lib.load_trace('val',name); P={u:[a['polyline'] for a in v] for u,v in A.items()}
R=lib.rows_by_uid('val')
out=[]
for u,r in R.items():
    gt=[np.asarray(g,float) for g in r['arms_gt']]; dec=[np.asarray(d,float) for d in P[u]]
    M=lib.match_pairs(dec,gt); mj={j for i,j,_ in M}; mi={i for i,j,_ in M}
    for j,g in enumerate(gt):
        if j in mj: continue
        L=lib.arclen(g)
        best=(99,None,None)
        for i,d in enumerate(dec):
            dd=lib._resample_polyline(d,spacing=2.0); D=cdist(dd,g); c=0.5*(D.min(1).mean()+D.min(0).mean())
            # partial: GT->pred mean only (does pred cover GT?), pred->gt only
            if c<best[0]: best=(c,i in mi,D.min(0).mean(), D.min(1).mean(), lib.arclen(d))
        # tip/base distance of GT to any pred point
        out.append((L,)+best[:1]+(best[1],)+tuple(best[2:]) if best[1] is not None else (L,99,None,None,None,None))
short=[o for o in out if o[0]<45]
print('missed short',len(short))
c=np.array([o[1] for o in short]); print('best cost q',np.percentile(c,[10,25,50,75,90]).round(1))
print('nearest pred is TP of another GT:',np.mean([o[2] for o in short if o[2] is not None]).round(2))
for o in sorted(short,key=lambda o:o[1])[:40:2]: print(np.round([o[0],o[1],o[3] or 0,o[4] or 0,o[5] or 0],1), o[2])
