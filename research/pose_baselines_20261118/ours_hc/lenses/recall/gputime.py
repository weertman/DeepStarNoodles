"""GPU rollout time: published hc.trace vs recall-decoder rollout (with/without a hard step-0 gate), interleaved."""
import sys, time; sys.path.insert(0, ".")
import torch; torch.set_num_threads(8)
import recall_decode as rd
from sup import hc, trace_superset
cache = hc.load_cache("val"); n = len(cache)
tracer, params = hc.load_tracer("cuda"); dec = rd.RecallDecoder()
def T(f):
    torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); return 1000 * (time.perf_counter() - t) / n
for rep in range(4):
    a = T(lambda: hc.trace(cache, tracer, params))
    b = T(lambda: trace_superset(cache, tracer, params, dec.seed_fn, host_out={}))
    c = T(lambda: trace_superset(cache, tracer, params, dec.seed_fn, host_out={}, hard_reject=0.9))
    print(f"rep{rep}: published trace+post {a:.1f}  recall rollout {b:.1f}  recall rollout hard0.9 {c:.1f} ms/crop", flush=True)
