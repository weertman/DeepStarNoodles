import sys, pickle, numpy as np, collections
sys.path.insert(0, "$CAMPAIGN/ours_hc"); sys.path.insert(0,".")
import hc
from scipy.spatial.distance import cdist
raw = pickle.load(open("raw/val_nosup.pkl","rb")); L = pickle.load(open("raw/val_nosup_labels.pkl","rb"))
cat = collections.Counter(); ex = collections.defaultdict(list)
for r in hc.rows("val"):
    u=r["uid"]; gt=[np.asarray(g,float) for g in r["arms_gt"]]
    if not gt: 
        cat["noGT"] += sum(l=="FP" for l in L[u]["lab"]); continue
    G = np.concatenate(gt); gid = np.concatenate([[j]*len(g) for j,g in enumerate(gt)])
    for i,(a,l) in enumerate(zip(raw[u], L[u]["lab"])):
        if l!="FP": continue
        p = np.asarray(a["polyline"],float); D = cdist(p,G); nn = D.min(1); on = nn<=6
        cmin = L[u]["C"][i].min()
        gids = set(gid[D.argmin(1)[on]])
        # how many GT arms cover >25% of the pred
        cover = collections.Counter(gid[D.argmin(1)[on]])
        big = [g for g,c in cover.items() if c>=0.2*len(p)]
        if cmin<=12: k="near(8-12)"
        elif on.mean()>0.8 and len(big)>=2: k="merged(on>=2 GT)"
        elif on.mean()>0.8: k="on1GT(frag/overshoot)"
        elif on.mean()>0.3: k="partly_on"
        else: k="off_GT"
        cat[k]+=1; ex[k].append((u,i,round(cmin,1),round(a["length_px"]),len(r["arms_gt"])))
print(cat)
for k in ex: print(k, ex[k][:6])
