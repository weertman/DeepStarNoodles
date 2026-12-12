"""All arm pairs with min separation <= 15 px, with pair features; per split."""
import sys, pickle, numpy as np
sys.path.insert(0,".")
import posthoc as P
split=sys.argv[1]
name=sys.argv[2] if len(sys.argv)>2 else "nosup"
raw=pickle.load(open(f"raw/{split}_{name}.pkl","rb"))
out={}
for u,arms in raw.items():
    d={}
    for i in range(len(arms)):
        for k in range(i+1,len(arms)):
            f=P.pair_feats(arms[i],arms[k])
            if f["minsep"]<=15: d[(i,k)]=f
    out[u]=d
pickle.dump(out,open(f"raw/{split}_{name}_pairfeats.pkl","wb"))
