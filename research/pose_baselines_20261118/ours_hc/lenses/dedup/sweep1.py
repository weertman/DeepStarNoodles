import sys, pickle, itertools, json, numpy as np
sys.path.insert(0,".")
import fasteval as F
split=sys.argv[1] if len(sys.argv)>1 else "val"
S=F.Split(split); PF=pickle.load(open(f"raw/{split}_nosup_pairfeats.pkl","rb"))
def pf(u,i,k): return PF[u].get((min(i,k),max(i,k)))
ORD={
 "default": lambda a:(a["base_score"]>0,a["length_px"],a["tip_score"]),
 "length": lambda a:(a["length_px"],),
 "tip": lambda a:(a["tip_score"],),
 "base_tip": lambda a:(a["base_score"]>0,a["tip_score"]),
 "tipxlen": lambda a:(a["tip_score"]*a["length_px"],),
}
def run(rule, order="default"):
    keep={}
    for u,arms in S.raw.items():
        o=sorted(range(len(arms)),key=lambda i:ORD[order](arms[i]),reverse=True); kept=[]
        for i in o:
            drop=False
            for j in kept:
                f=pf(u,i,j)
                if f is None: continue
                # orient: a = candidate i, b = kept j ; ov_cand = frac of i on j
                ov_c = f["ov_a"] if i<j else f["ov_b"]
                if rule(f, ov_c, arms[i], arms[j]): drop=True; break
            if not drop: kept.append(i)
        keep[u]=kept
    return S.score_subset(keep)
def builtin_rule(dup_id=1.2, dup_ov=0.55, frag_id=0.7, frag_len=0.6, frag_gap=12.0):
    def r(f,ovc,a,b):
        if f["idd"]>dup_id: return False
        if f["ov_short"]>=dup_ov: return True
        return f["idd"]<=frag_id and a["length_px"]<=frag_len*b["length_px"] and f["minsep"]<=frag_gap
    return r
res=[]
def rec(name, **kw):
    r=run(**kw); r["name"]=name; res.append(r); print(name, r, flush=True)
rec("builtin", rule=builtin_rule())
for o in ORD: rec(f"chamfer<5 ord={o}", rule=lambda f,ovc,a,b: f["chamfer"]<5, order=o)
for c in [3,4,5,6,7,8]:
    rec(f"chamfer<{c}", rule=lambda f,ovc,a,b,c=c: f["chamfer"]<c)
    rec(f"builtin|chamfer<{c}", rule=lambda f,ovc,a,b,c=c: builtin_rule()(f,ovc,a,b) or f["chamfer"]<c)
for di in [0.8,1.2,1.6,2.0,3.0,9]:
    for dv in [0.4,0.55,0.7,0.85]:
        rec(f"dup id{di} ov{dv} (no frag)", rule=lambda f,ovc,a,b,di=di,dv=dv: f["idd"]<=di and f["ov_short"]>=dv)
json.dump(res,open(f"sweep1_{split}.json","w"))
