import sys, pickle, numpy as np, collections
sys.path.insert(0,"."); sys.path.insert(0,"$CAMPAIGN/ours_hc")
import hc, diag, dedup, posthoc as P
raw=pickle.load(open("raw/val_nosup.pkl","rb")); Q,PP=pickle.load(open("raw/val_nosup_qp.pkl","rb"))
def keep_learned(u):
    kept=[]
    for i in np.argsort(-Q[u],kind="stable"):
        if Q[u][i]<0.2: continue
        if any(PP[u].get((min(i,j),max(i,j)),0)>0.3 for j in kept): continue
        kept.append(int(i))
    return [raw[u][i] for i in kept]
for name,fn in [("builtin",lambda u:P.builtin(raw[u])),("simple",lambda u:dedup.dedup_simple(raw[u])),("learned",keep_learned)]:
    c=collections.Counter(); npair=0; n=0
    for r in hc.rows("val"):
        u=r["uid"]; arms=fn(u); gt=[np.asarray(g,float) for g in r["arms_gt"]]
        lab,_,_=diag.label(arms,gt); c.update(lab); n+=len(arms)
        # near-identical pairs (Chamfer<8, as in VERIFIED S5)
        for i in range(len(arms)):
            for k in range(i+1,len(arms)):
                if P.chamfer(np.asarray(arms[i]["polyline"],float),np.asarray(arms[k]["polyline"],float))[0]<8: npair+=1
    print(name,dict(c),"pairs<8px per 100 preds %.2f"%(100*npair/n))
