import json,sys,numpy as np
sys.path.insert(0,'/workspace/pb/core_snapshot')
from deepstarnoodles.evaluate_decode import match_arms,_resample_polyline,endpoint_errors
from scipy.spatial import cKDTree
rows=[json.loads(l) for l in open('data/val.jsonl')]
pred=json.load(open(sys.argv[1]))
def mnn(a,b): return cKDTree(b).query(a)[0].mean()
def L(p): return np.linalg.norm(np.diff(p,axis=0),axis=1).sum()
mt=[];nm=[]
for r in rows:
    gt=[np.asarray(g,np.float32) for g in r['arms_gt']]
    dec=[np.asarray(d,np.float32).reshape(-1,2) for d in pred[r['uid']]]
    dec=[d for d in dec if len(d)>=2]
    m=match_arms(dec,gt,8.0)
    ud={i for i,_,_ in m['matches']}; ug={j for _,j,_ in m['matches']}
    for i,j,c in m['matches']:
        d=_resample_polyline(dec[i],2.0); b,t=endpoint_errors(d,gt[j])
        mt.append((c,b,t,L(d)/L(gt[j]),mnn(d,gt[j]),mnn(gt[j],d),L(gt[j])))
    # near misses: unmatched gt with unmatched pred within 16
    pairs=[]
    for j in range(len(gt)):
        if j in ug: continue
        for i in range(len(dec)):
            if i in ud: continue
            d=_resample_polyline(dec[i],2.0)
            c=0.5*(mnn(d,gt[j])+mnn(gt[j],d))
            if c<=16: pairs.append((c,i,j))
    pairs.sort(); a=set();bset=set()
    for c,i,j in pairs:
        if i in a or j in bset: continue
        a.add(i);bset.add(j)
        d=_resample_polyline(dec[i],2.0); b,t=endpoint_errors(d,gt[j])
        nm.append((c,b,t,L(d)/L(gt[j]),mnn(d,gt[j]),mnn(gt[j],d),L(gt[j])))
mt=np.array(mt);nm=np.array(nm)
np.set_printoptions(precision=2,suppress=True)
for name,X in [('matched',mt),('nearmiss',nm)]:
    print(name,len(X))
    for k,lab in enumerate(['chamfer','base_err','tip_err','len_ratio','pred->gt','gt->pred','gtlen']):
        print(f'  {lab:10s}',np.percentile(X[:,k],[10,25,50,75,90]))
# for near misses: which dominates
print('nearmiss base>tip frac',(nm[:,1]>nm[:,2]).mean(), 'pred->gt > gt->pred frac',(nm[:,4]>nm[:,5]).mean())
print('nearmiss with len ratio<0.8',(nm[:,3]<0.8).mean(),'>1.25',(nm[:,3]>1.25).mean())
