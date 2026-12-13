import sys, time, cProfile, pstats; sys.path.insert(0, ".")
import torch; torch.set_num_threads(8)
import recall_decode as rd
from sup import hc, trace_superset, host_fields
rows = hc.rows("val")[:64]
cache = {r["uid"]: torch.load(hc.SPLITS["val"][1] / f"{r['uid']}.pt") for r in rows}
tracer, params = hc.load_tracer("cuda")
dec = rd.RecallDecoder()
H = {}
W = trace_superset(cache, tracer, params, dec.seed_fn, host_out=H)
def go():
    us = list(cache)
    for i in range(0, len(us), 16): dec.post_batch([(W[u], H[u]) for u in us[i:i+16]])
t = time.perf_counter(); go(); print("post ms/crop", 1000 * (time.perf_counter() - t) / len(cache))
cProfile.run("go()", "$SCRATCH/prof.out")
pstats.Stats("$SCRATCH/prof.out").sort_stats("cumulative").sort_stats("tottime").print_stats(15)
