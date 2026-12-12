import sys, pickle, numpy as np, collections
sys.path.insert(0, "$CAMPAIGN/ours_hc"); sys.path.insert(0,".")
import hc, posthoc as P
split = sys.argv[1] if len(sys.argv)>1 else "val"
raw = pickle.load(open(f"raw/{split}_nosup.pkl","rb")); L = pickle.load(open(f"raw/{split}_nosup_labels.pkl","rb"))
rows=[]
for u,arms in raw.items():
    lab=L[u]["lab"]; C=L[u]["C"]; m=L[u]["m"]; inv={j:i for i,j in m.items()}
    for i,a in enumerate(arms):
        for k,b in enumerate(arms):
            if k<=i: continue
            f=P.pair_feats(a,b)
            if f["chamfer"]>20: continue
            # pair type
            li,lk=lab[i],lab[k]
            gi = C[i].argmin() if C.shape[1] else -1; gk = C[k].argmin() if C.shape[1] else -1
            if li=="TP" and lk=="TP": t="TPTP"
            elif {li,lk}=={"TP","DUP"} and gi==gk: t="DUPpair"
            elif li=="DUP" and lk=="DUP" and gi==gk: t="DUPDUP"
            else: t="other:"+"".join(sorted([li,lk]))
            f.update(t=t,u=u,i=i,k=k,len_i=a["length_px"],len_k=b["length_px"],ts_i=a["tip_score"],ts_k=b["tip_score"],bs_i=a["base_score"],bs_k=b["base_score"])
            rows.append(f)
pickle.dump(rows, open(f"raw/{split}_pairs.pkl","wb"))
import pandas as pd
df=pd.DataFrame(rows)
print(df.t.value_counts())
pd.set_option("display.width",200)
for t in ["TPTP","DUPpair","DUPDUP"]:
    print(t); print(df[df.t==t][["chamfer","ov_short","tipdist","basedist","idd","minsep"]].describe(percentiles=[.05,.25,.5,.75,.95]).round(2))
