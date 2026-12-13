import sys; sys.path.insert(0, ".")
from feats import *
import recall_decode as rd
from sup import trace_superset
import time
rows = hc.rows("val")[:48]
cache = {r["uid"]: torch.load(hc.SPLITS["val"][1] / f"{r['uid']}.pt") for r in rows}
tracer, params = hc.load_tracer("cuda"); dec = rd.RecallDecoder()
W = trace_superset(cache, tracer, params, dec.seed_fn)
mx = 0; t1 = t2 = 0
for u in cache:
    arms = arms_from_walkers(W[u], host_fields(cache[u]["raw"]), invalid_thr=None, emit_lost=True, dedup=False)
    act, emb = act_emb(cache[u]["raw"])
    a = time.perf_counter(); F1, _ = arm_features(arms, act, emb); b = time.perf_counter(); F2, _ = arm_features_fast(arms, act, emb); c = time.perf_counter()
    t1 += b - a; t2 += c - b
    if len(arms): mx = max(mx, float(np.abs(F1 - F2).max()))
print("max abs diff", mx, "ms/crop slow", 1000 * t1 / len(cache), "fast", 1000 * t2 / len(cache))
