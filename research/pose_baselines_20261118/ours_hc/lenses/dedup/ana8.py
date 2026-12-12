import sys, pickle, numpy as np, collections
sys.path.insert(0,"."); sys.path.insert(0,"$CAMPAIGN/ours_hc")
import hc, diag
raw=pickle.load(open("raw/val_nosup.pkl","rb")); Q,PP=pickle.load(open("raw/val_nosup_qp.pkl","rb"))
c=collections.Counter(); mx=[]
for r in hc.rows("val"):
    u=r["uid"]; kept=[]
    for i in np.argsort(-Q[u],kind="stable"):
        if Q[u][i]<0.2: continue
        if any(PP[u].get((min(i,j),max(i,j)),0)>0.3 for j in kept): continue
        kept.append(int(i))
    arms=[raw[u][i] for i in kept]; gt=[np.asarray(g,float) for g in r["arms_gt"]]
    lab,m,C=diag.label(arms,gt); matched=set(m.values())
    for a,(i,l) in zip(kept,enumerate(lab)):
        if l=="TP": continue
        if not C.shape[1]: c["noGT"]+=1; continue
        g=C[i].argmin(); cm=C[i,g]
        k=("DUP" if l=="DUP" else ("near" if cm<=12 else "far"))+("/GTmatched" if g in matched else "/GTfree")
        c[k]+=1
        # max pair p with any kept arm
        mx.append((k, max([PP[u].get((min(a,j),max(a,j)),0) for j in kept if j!=a] or [0]), Q[u][a]))
print(c)
import pandas as pd; d=pd.DataFrame(mx,columns=["k","pmax","q"]); print(d.groupby("k")[["pmax","q"]].median().round(2))
