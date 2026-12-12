"""Time dedup parts per crop (CPU, 1 thread) on 150 val crops; raw fields as stored in the cache (torch float32)."""
import sys, pickle, time, torch, numpy as np
torch.set_num_threads(1)
sys.path.insert(0,"."); import dedup, posthoc as P
raw=pickle.load(open("raw/val_nosup.pkl","rb")); us=list(raw)[:150]
B="$CAMPAIGN/ours_hc/cache_val/"
c={u:torch.load(B+u+".pt")["raw"] for u in us}
def T(f, reps=3):
    best=1e9
    for _ in range(reps):
        t=time.perf_counter(); [f(u) for u in us]; best=min(best,time.perf_counter()-t)
    return 1000*best/len(us)
print("arm_features ms/crop %.2f"%T(lambda u: dedup.arm_features(raw[u],c[u])))
print("dedup total ms/crop %.2f"%T(lambda u: dedup.dedup_arms(raw[u],c[u])))
print("builtin ms/crop %.2f"%T(lambda u: P.builtin(raw[u])))
print("mean arms/crop", np.mean([len(raw[u]) for u in us]))
