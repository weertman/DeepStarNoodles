"""End-to-end check of the recall decoder on val with the real rollout, plus timing vs the published decode."""
import sys, time, json; sys.path.insert(0, ".")
import torch
torch.set_num_threads(8)
import recall_decode as rd
from sup import hc
cache = hc.load_cache("val")
tracer, params = hc.load_tracer("cuda")
for rep in range(2):
    torch.cuda.synchronize(); t = time.perf_counter(); base = hc.trace(cache, tracer, params); torch.cuda.synchronize(); tb = time.perf_counter() - t
    print("published decode", round(1000 * tb / len(cache), 1), "ms/crop", flush=True)
sb = hc.score({u: [a["polyline"] for a in v] for u, v in base.items()}); print("published", sb)
for rep in range(2):
    dec = rd.RecallDecoder(**(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}))
    arms = dec.decode(cache, tracer, params)
    T = dec.timing; print("recall decode: trace", round(1000 * T["trace"] / T["n"], 1), "post", round(1000 * T["post"] / T["n"], 1), "ms/crop", flush=True)
s = hc.score({u: [a["polyline"] for a in v] for u, v in arms.items()}); print("recall", s)
