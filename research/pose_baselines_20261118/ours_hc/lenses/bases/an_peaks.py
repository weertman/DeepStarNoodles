import lib, numpy as np, torch, sys
sys.path.insert(0, "$CAMPAIGN/core_snapshot")
from deepstarnoodles.decode import find_peaks
import hc
A=lib.load_trace('val','base'); P={u:[a['polyline'] for a in v] for u,v in A.items()}
R=lib.rows_by_uid('val'); cache=hc.load_cache('val')
rec=[]
for u,r in R.items():
    raw=cache[u]['raw']; bh=torch.sigmoid(raw[8]).numpy()
    pk=find_peaks(bh,0.05,3)
    gt=[np.asarray(g,float) for g in r['arms_gt']]; dec=[np.asarray(d,float) for d in P[u]]
    for i,j,c in lib.match_pairs(dec,gt):
        d,g=dec[i],gt[j]
        gb=g[0]; pb=d[0]
        if len(pk):
            dg=np.linalg.norm(pk[:,:2]-gb,axis=1); dp=np.linalg.norm(pk[:,:2]-pb,axis=1)
            kg=int(np.argmin(dg)); kp=int(np.argmin(dp))
            rec.append((np.linalg.norm(pb-gb), dg[kg], pk[kg,2], dp[kp], pk[kp,2], np.linalg.norm(pk[kp,:2]-gb), bh[int(round(gb[1])),int(round(gb[0]))], bh[int(round(pb[1])),int(round(pb[0]))]))
x=np.array(rec)
print('n',len(x))
print('pred base->GT base q', np.percentile(x[:,0],[25,50,75,90]).round(1))
print('nearest peak to GT base dist q', np.percentile(x[:,1],[25,50,75,90]).round(1), 'score med', np.median(x[:,2]).round(2))
print('nearest peak to PRED base dist q', np.percentile(x[:,3],[25,50,75,90]).round(1))
print('that peak -> GT base q', np.percentile(x[:,5],[25,50,75,90]).round(1))
print('base heat at GT base q', np.percentile(x[:,6],[10,25,50,75,90]).round(2), ' at pred base', np.percentile(x[:,7],[10,25,50,75,90]).round(2))
# if snap when nearest peak within R
for Rr in [3,5,8,12]:
    m=x[:,3]<=Rr; new=np.where(m,x[:,5],x[:,0]); print('snap R',Rr,'frac',m.mean().round(3),'mean base dist',x[:,0].mean().round(2),'->',new.mean().round(2), 'reach5', (x[:,0]<=5).mean().round(3),'->',(new<=5).mean().round(3))
