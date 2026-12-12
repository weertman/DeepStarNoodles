"""merge experiments (modified polylines -> hc.score)."""
import sys, pickle, numpy as np, time
sys.path.insert(0,"."); sys.path.insert(0,"$CAMPAIGN/ours_hc")
import hc, merge as M
split="val"
raw=pickle.load(open(f"raw/{split}_nosup.pkl","rb")); PF=pickle.load(open(f"raw/{split}_nosup_pairfeats.pkl","rb"))
def pf(u,i,k): return PF[u].get((min(i,k),max(i,k)))
def run(rule, key=lambda a:(a["tip_score"],), mkw=None):
    preds={}
    for u,arms in raw.items():
        o=sorted(range(len(arms)),key=lambda i:key(arms[i]),reverse=True); kept=[]; merged={}
        for i in o:
            hit=None
            for j in kept:
                f=pf(u,i,j)
                if f is not None and rule(f): hit=j; break
            if hit is None: kept.append(i); merged[i]=[]
            else: merged[hit].append(i)
        out=[]
        for j in kept:
            P=np.asarray(arms[j]["polyline"],float)
            if mkw is not None:
                for d in merged[j]: P=M.merge_into(P, arms[d]["polyline"], **mkw)
            out.append(P)
        preds[u]=out
    return hc.score(preds)
rule=lambda f: f["chamfer"]<6 or f["ov_short"]>=0.5
print("drop", run(rule))
for name,mkw in [("avg only",dict(extend_base=False)),("avg w.3",dict(extend_base=False,w=0.3)),("base only",dict(avg=False)),
                 ("avg+base",{}),("avg+base+tip",dict(extend_tip=True)),("base gate 12",dict(avg=False,base_gate=12)),("base gate 4",dict(avg=False,base_gate=4))]:
    t=time.time(); r=run(rule,mkw=mkw); print(name, r, "%.1fs"%(time.time()-t), flush=True)
