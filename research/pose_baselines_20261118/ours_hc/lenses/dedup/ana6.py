import sys, pickle, numpy as np, collections
sys.path.insert(0,"."); sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from scipy.spatial.distance import cdist
raw=pickle.load(open("raw/val_nosup.pkl","rb")); L=pickle.load(open("raw/val_nosup_labels.pkl","rb"))
c=collections.Counter(); dirs=[]
for r in hc.rows("val"):
    u=r["uid"]; C=L[u]["C"]; m=L[u]["m"]; matched=set(m.values())
    for i,l in enumerate(L[u]["lab"]):
        if l!="FP" or not C.shape[1]: continue
        g=C[i].argmin()
        if C[i,g]>12: continue
        un = g not in matched
        G=np.asarray(r["arms_gt"][g]); p=np.asarray(raw[u][i]["polyline"])
        D=cdist(p,G); pg=D.min(1).mean(); gp=D.min(0).mean()
        lg=np.linalg.norm(np.diff(G,axis=0),axis=1).sum()
        c["GT unmatched" if un else "GT matched"]+=1
        if un: dirs.append((pg,gp,raw[u][i]["length_px"]/lg, np.linalg.norm(p[0]-G[0]), np.linalg.norm(p[-1]-G[-1])))
print(c); d=np.array(dirs); print("pred->gt, gt->pred, len ratio, base err, tip err medians", np.median(d,0).round(2))
print("frac base err>8", (d[:,3]>8).mean().round(2), "tip err>8", (d[:,4]>8).mean().round(2))
