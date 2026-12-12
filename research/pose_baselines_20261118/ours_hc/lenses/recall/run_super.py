import sys, pickle, time; sys.path.insert(0,'.')
from sup import *
split = sys.argv[1]; tag = sys.argv[2]; thr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.02
torch.set_num_threads(8)
cache = hc.load_cache(split)
tracer, params = hc.load_tracer("cuda")
def seed_fn(u, hf):
    s = local_maxima(hf[3], thr)
    return np.concatenate([s, np.zeros((len(s), 1), np.float32)], 1)
t = time.time()
W = trace_superset(cache, tracer, params, seed_fn)
print("traced", sum(len(v) for v in W.values()), "walkers in", time.time() - t)
HF = {u: host_fields(c["raw"]) for u, c in cache.items()}
pickle.dump(dict(W=W, HF={u: h[:4] for u, h in HF.items()}), open(f"$SCRATCH/super_{tag}.pkl", "wb"))
