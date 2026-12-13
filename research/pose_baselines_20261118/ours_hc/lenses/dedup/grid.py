import sys, pickle, json, numpy as np
sys.path.insert(0,"."); sys.path.insert(0,"$CAMPAIGN/ours_hc")
import hc, fasteval as F, dedup
S=F.Split("val"); cache=hc.load_cache("val")
Q={};PP={}
for u,arms in S.raw.items():
    if not arms: Q[u]=np.zeros(0);PP[u]={};continue
    Q[u]=dedup._logit(dedup._M["arm"],dedup.arm_features(arms,cache[u]["raw"]))
    polys=[np.asarray(a["polyline"],float) for a in arms]; P={}
    for i in range(len(arms)):
        for k in range(i+1,len(arms)):
            d=np.sqrt(((polys[i][:,None]-polys[k][None])**2).sum(-1))
            if d.min()>15: continue
            f=dedup.pair_features(arms[i],arms[k],d)
            if f[0]<12 or f[1]>=0.25: P[(i,k)]=float(dedup._logit(dedup._M["pair"],[f])[0])
    PP[u]=P
pickle.dump((Q,PP),open("raw/val_nosup_qp.pkl","wb"))
res=[]
for qm in [0,0.1,0.15,0.2,0.25,0.3]:
    for pd in [0.2,0.25,0.3,0.35,0.4,0.5]:
        keep={}
        for u,arms in S.raw.items():
            kept=[]
            for i in np.argsort(-Q[u],kind="stable"):
                if Q[u][i]<qm: continue
                if any(PP[u].get((min(i,j),max(i,j)),0)>pd for j in kept): continue
                kept.append(int(i))
            keep[u]=kept
        r=S.score_subset(keep); r.update(q_min=qm,p_dup=pd); res.append(r)
        print(qm,pd,r["f1_8"],r["f1_4"],r["p_8"],r["r_8"],flush=True)
json.dump(res,open("grid_val.json","w"))
