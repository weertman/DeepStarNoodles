import sys, pickle, numpy as np, collections
sys.path.insert(0, "$CAMPAIGN/ours_hc"); sys.path.insert(0,".")
import hc, posthoc as P
raw = pickle.load(open("raw/val_nosup.pkl","rb")); L = pickle.load(open("raw/val_nosup_labels.pkl","rb"))
pl = lambda A: {u:[a["polyline"] for a in v] for u,v in A.items()}
# oracle: drop all DUP
orc = {u:[a for a,l in zip(v,L[u]["lab"]) if l!="DUP"] for u,v in raw.items()}
print("oracle drop DUP", hc.score(orc and pl(orc)))
orc2 = {u:[a for a,l in zip(v,L[u]["lab"]) if l=="TP"] for u,v in raw.items()}
print("oracle TP only", hc.score(pl(orc2)))
cnt = collections.Counter(l for u in L for l in L[u]["lab"]); print("nosup labels", cnt)
# what builtin keeps/drops
kept_ids = {}
for u,v in raw.items():
    k = P.builtin(v); ids = {id(a) for a in k}
    for a,l in zip(v, L[u]["lab"]):
        kept_ids.setdefault(("kept" if id(a) in ids else "dropped", l), 0); kept_ids[("kept" if id(a) in ids else "dropped", l)] += 1
print(kept_ids)
# stop reasons by label
sr = collections.Counter((a["stop_reason"], l) for u,v in raw.items() for a,l in zip(v,L[u]["lab"]))
print(sorted(sr.items()))
