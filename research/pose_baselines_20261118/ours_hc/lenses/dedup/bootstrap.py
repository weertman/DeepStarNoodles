"""Paired group bootstrap (split_group_id, 2000 draws) of F1 differences on val."""
import sys, pickle, json, numpy as np, torch
sys.path.insert(0,"."); sys.path.insert(0,"$CAMPAIGN/ours_hc")
import hc, fasteval as F, dedup, posthoc as P
S=F.Split("val"); rows=hc.rows("val"); cache=hc.load_cache("val")
def idx(sub, arms): ids={id(a) for a in sub}; return [i for i,a in enumerate(arms) if id(a) in ids]
sets={"builtin":{u:idx(P.builtin(a),a) for u,a in S.raw.items()},
      "simple":{u:idx(dedup.dedup_simple(a),a) for u,a in S.raw.items()},
      "learned":{u:idx(dedup.dedup_arms(a,cache[u]["raw"]),a) for u,a in S.raw.items()}}
def counts(keep):
    out={}
    for r in rows:
        u=r["uid"]; c=[]
        for tol in (4,8):
            s=S.score_subset({u:keep[u]},tols=(tol,)); n=len(keep[u]); g=S.ngt[u]
            tp=round(s[f"r_{tol}"]*g) if g else 0; c+= [tp, n-tp, g-tp]
        out[u]=c
    return out
C={k:counts(v) for k,v in sets.items()}
groups={}
for r in rows: groups.setdefault(r["split_group_id"],[]).append(r["uid"])
G=list(groups); A={k:np.array([np.sum([C[k][u] for u in groups[g]],0) for g in G]) for k in C}
f1=lambda t: 2*t[...,0]/np.maximum(2*t[...,0]+t[...,1]+t[...,2],1)
rng=np.random.default_rng(20261120); res={}
for k in ["simple","learned"]:
    for j,tol in [(0,4),(3,8)]:
        d=[]
        for _ in range(2000):
            s=rng.integers(0,len(G),len(G))
            a=A[k][s].sum(0)[j:j+3]; b=A["builtin"][s].sum(0)[j:j+3]; d.append(f1(a)-f1(b))
        pt=f1(A[k].sum(0)[j:j+3])-f1(A["builtin"].sum(0)[j:j+3])
        res[f"{k}-builtin@{tol}"]=[round(float(pt),4)]+[round(float(x),4) for x in np.percentile(d,[2.5,97.5])]
print(json.dumps(res,indent=0))
json.dump(res,open("bootstrap_val.json","w"))
