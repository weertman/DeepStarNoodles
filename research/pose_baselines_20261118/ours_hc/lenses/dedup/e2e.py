"""End-to-end check of dedup.py on a raw (suppression-off) dump + timing on CPU (single thread)."""
import sys, pickle, time, numpy as np
sys.path.insert(0,"."); sys.path.insert(0,"$CAMPAIGN/ours_hc")
import hc, dedup, posthoc as P
split=sys.argv[1] if len(sys.argv)>1 else "val"; name=sys.argv[2] if len(sys.argv)>2 else "nosup"
raw=pickle.load(open(f"raw/{split}_{name}.pkl","rb")); cache=hc.load_cache(split)
t=time.perf_counter(); out={u:dedup.dedup_arms(a,cache[u]["raw"]) for u,a in raw.items()}; t1=time.perf_counter()-t
t=time.perf_counter(); bi={u:P.builtin(a) for u,a in raw.items()}; t2=time.perf_counter()-t
pl=lambda A:{u:[a["polyline"] for a in v] for u,v in A.items()}
print(name,"dedup",hc.score(pl(out),split=split),"n",sum(map(len,out.values())),"ms/crop %.2f"%(1000*t1/len(raw)))
print(name,"builtin",hc.score(pl(bi),split=split),"ms/crop %.2f"%(1000*t2/len(raw)))
