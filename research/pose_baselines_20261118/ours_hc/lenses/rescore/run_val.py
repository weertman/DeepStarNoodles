"""End-to-end val check of the final setting from the cached Hydra outputs: wide trace (GPU) -> rescore -> hc.score.
Also times the post-processing (features + classifiers + NMS) per crop. usage: run_val.py [thr dup]"""
import sys, time, json, numpy as np, torch
sys.path.insert(0, "$CAMPAIGN/ours_hc"); sys.path.insert(0, "$CAMPAIGN/ours_hc/lenses/rescore")
import hc, my_tracer, rescore
torch.set_num_threads(8)
thr, dup = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (0.65, 0.4)
cache = hc.load_cache("val")
tracer, params = hc.load_tracer("cuda", **rescore.WIDE_PARAMS)
# stock tracer: the final arm model does not use the GRU statistics recorded by my_tracer
t = time.time(); arms = hc.trace(cache, tracer, params); torch.cuda.synchronize(); t_trace = time.time() - t
R = rescore.Rescorer(thr=thr, dup=dup)
torch.set_num_threads(1)  # avoid torch/sklearn OpenMP spin contention in the post-processing timing
_w = list(cache)[:16]; R([arms[u] for u in _w], [cache[u]['raw'].numpy() for u in _w])  # warm-up
uids = list(cache); kept = {}
t = time.time()
for i in range(0, len(uids), 16):          # same batching as hc.trace
    b = uids[i:i + 16]
    raws = [cache[u]["raw"].numpy() for u in b]
    for u, k in zip(b, R([arms[u] for u in b], raws)): kept[u] = k
t_post = time.time() - t
s = hc.score({u: [a["polyline"] for a in v] for u, v in kept.items()})
res = dict(thr=thr, dup=dup, **{k: float(v) for k, v in s.items()}, trace_ms=1000 * t_trace / len(uids), post_ms=1000 * t_post / len(uids))
print(json.dumps(res))
open("$CAMPAIGN/ours_hc/lenses/rescore/results.jsonl", "a").write(json.dumps(dict(exp="FINAL_end_to_end", **res)) + "\n")
