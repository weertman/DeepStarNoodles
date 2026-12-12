import lib, numpy as np, basefix as bf
A=lib.load_trace('val','raw'); R=lib.rows_by_uid('val')
P={u:[np.asarray(a['polyline'],float) for a in v] for u,v in A.items()}
Pt={u:list(v) for u,v in P.items()}; Pb={u:list(v) for u,v in P.items()}; rec=[]
for u,r in R.items():
    gt=[np.asarray(g,float) for g in r['arms_gt']]
    for i,j,c in lib.match_pairs(P[u],gt):
        d=P[u][i]; dr=d[::-1]; g=gt[j][::-1]
        t,n,cum=bf.frame(dr); s,nn=bf.targets(dr,g,t,n); rec.append((s,nn))
        Pt[u][i]=bf.move_base(dr,s)[::-1]   # oracle along-axis tip
        db=bf.move_base(d,bf.targets(d,gt[j],*bf.frame(d)[:2])[0])
        Pb[u][i]=bf.move_base(db[::-1],s)[::-1]  # both ends
x=np.array(rec); print('tip s (+ = GT tip inside trace, i.e. overshoot) q',np.percentile(x[:,0],[10,25,50,75,90]).round(1),'mean|s|',np.abs(x[:,0]).mean().round(2),' lat',np.abs(x[:,1]).mean().round(2))
for nm,PP in [('oracle_tip_along',Pt),('oracle_both_along',Pb)]:
    s=lib.summarize(PP); print(nm,{k:s[k] for k in ['f1_2','f1_4','f1_8','len_ratio']})
