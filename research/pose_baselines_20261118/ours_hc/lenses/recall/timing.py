"""CPU post-processing cost: recall decoder post vs the published host-side post, same walkers (val, 478 crops)."""
import sys, time; sys.path.insert(0, ".")
import numpy as np, torch; torch.set_num_threads(8)
import recall_decode as rd
from sup import hc, trace_superset, arms_from_walkers
from deepstarnoodles.decode import find_peaks
rows = hc.rows("val")
cache = {r["uid"]: torch.load(hc.SPLITS["val"][1] / f"{r['uid']}.pt") for r in rows}
tracer, params = hc.load_tracer("cuda"); dec = rd.RecallDecoder()
H = {}; W = trace_superset(cache, tracer, params, dec.seed_fn, host_out=H)
us = list(cache)
for rep in range(3):
    t = time.perf_counter()
    for i in range(0, len(us), 16): dec.post_batch([(W[u], H[u]) for u in us[i:i + 16]])
    tm = time.perf_counter() - t
    t = time.perf_counter()
    for u in us:   # published host post: tip>=0.2 seeds, p_invalid gate 0.6, drop lost, smoothing, base lookup, dedup
        keep = {(int(x), int(y)) for x, y, s in find_peaks(H[u][0][3], 0.2, 4)}
        ws = [w for w in W[u] if (int(w["seed"][0]), int(w["seed"][1])) in keep]
        arms_from_walkers(ws, H[u][0], invalid_thr=0.6, emit_lost=False, dedup=True)
    tp = time.perf_counter() - t
    print(f"rep{rep}: recall post {1000*tm/len(us):.1f} ms/crop, published-equivalent post {1000*tp/len(us):.1f} ms/crop, extra {1000*(tm-tp)/len(us):.1f}", flush=True)
