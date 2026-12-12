"""End-to-end check: published tracer from the val cache -> ArmFilter -> paper scorer; times the filter.

CUDA_VISIBLE_DEVICES=1 python apply_val.py
"""
import sys, time, json
sys.path.insert(0, "$CAMPAIGN/ours_hc")
sys.path.insert(0, "$CAMPAIGN/ours_hc/lenses/shape")
import numpy as np, torch, hc
from deepstarnoodles.noodle_tracer import trace_arms_noodle_batch
from fastfilter import ArmFilter, CH

cache = hc.load_cache("val"); tracer, params = hc.load_tracer("cuda"); filt = ArmFilter.load()
uids = list(cache); base, filt_out = {}, {}
t_trace = t_filter = t_xfer = 0.0
with torch.no_grad():
    for i in range(0, len(uids), 16):
        b = uids[i:i + 16]
        raw = torch.stack([cache[u]["raw"] for u in b]).cuda(); x = torch.stack([cache[u]["x"].float() for u in b]).cuda()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        arms = trace_arms_noodle_batch(raw, x, tracer, params)
        torch.cuda.synchronize(); t1 = time.perf_counter()
        t2 = time.perf_counter()
        kept = filt.filter_batch(arms, raw)                # samples the 6 channels on the GPU
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        t_trace += t1 - t0; t_xfer += t2 - t1; t_filter += t3 - t2
        for u, a, k in zip(b, arms, kept):
            base[u] = [d["polyline"] for d in a]; filt_out[u] = [d["polyline"] for d in k]
n = len(uids)
res = dict(base=hc.score(base, tols=(2, 3, 4, 6, 8)), filtered=hc.score(filt_out, tols=(2, 3, 4, 6, 8)),
           ms_per_crop=dict(trace=1000 * t_trace / n, filter_incl_gpu_sampling=1000 * t_filter / n))
print(json.dumps(res, indent=1, default=float))
json.dump(res, open("$CAMPAIGN/ours_hc/lenses/shape/apply_val.json", "w"), indent=1, default=float)
