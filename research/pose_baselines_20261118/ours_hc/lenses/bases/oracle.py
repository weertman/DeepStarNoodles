import lib, numpy as np, pickle
from sim_extend import ext
A=lib.load_trace('val','base'); R=lib.rows_by_uid('val')
P={u:[np.asarray(a['polyline'],float) for a in v] for u,v in A.items()}
P_or={u:list(v) for u,v in P.items()}; P_snap={u:list(v) for u,v in P.items()}
for u,r in R.items():
    gt=[np.asarray(g,float) for g in r['arms_gt']]
    for i,j,c in lib.match_pairs(P[u],gt):
        d=P[u][i]; cum=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(d,axis=0),axis=1))])
        k=min(np.searchsorted(cum,8.0),len(d)-1); t=d[k]-d[0]; t/=np.linalg.norm(t)+1e-9
        sg=float(np.dot(gt[j][0]-d[0],t)); P_or[u][i]=ext(d,-sg)
        # full oracle: replace base point by GT base exactly (prepend)
        P_snap[u][i]=np.vstack([gt[j][0],ext(d,-sg)[1:]]) if sg>0 else np.vstack([gt[j][0],d])
for nm,PP in [('base',P),('oracle_along',P_or),('oracle_gtbase',P_snap)]:
    s=lib.summarize(PP); print(nm,{x:s[x] for x in ['f1_2','f1_4','f1_8','base_dist','len_ratio']})
