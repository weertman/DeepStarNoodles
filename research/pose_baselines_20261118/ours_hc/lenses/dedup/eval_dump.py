"""Evaluate a raw dump (tracer variant) under: no suppression, built-in, best simple rule."""
import sys, pickle
sys.path.insert(0,".")
import fasteval as F, posthoc as P
name=sys.argv[1]; split=sys.argv[2] if len(sys.argv)>2 else "val"
S=F.Split(split,name); PF=pickle.load(open(f"raw/{split}_{name}_pairfeats.pkl","rb"))
n=sum(map(len,S.raw.values()))
print(name,"n",n,"nosup",S.score_subset({u:range(len(v)) for u,v in S.raw.items()}))
print(name,"builtin",S.score_subset({u:[i for i,a in enumerate(v) if any(a is b for b in P.builtin(v))] for u,v in S.raw.items()}))
def run(rule):
    keep={}
    for u,arms in S.raw.items():
        o=sorted(range(len(arms)),key=lambda i:arms[i]["tip_score"],reverse=True); kept=[]
        for i in o:
            if not any((f:=PF[u].get((min(i,j),max(i,j)))) is not None and rule(f) for j in kept): kept.append(i)
        keep[u]=kept
    return S.score_subset(keep)
print(name,"rule ch<6|ov>=.5 tip", run(lambda f: f["chamfer"]<6 or f["ov_short"]>=0.5))
