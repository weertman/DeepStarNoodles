"""GPU trace time: published params vs WIDE candidate params (alternating, 2 reps)."""
import sys, time, torch
sys.path.insert(0, "$CAMPAIGN/ours_hc"); sys.path.insert(0, "$CAMPAIGN/ours_hc/lenses/rescore")
import hc, my_tracer, rescore
torch.set_num_threads(8)
cache = hc.load_cache("val")
cfg = {"published": ({}, hc.trace_arms_noodle_batch), "wide+stats": (rescore.WIDE_PARAMS, my_tracer.trace_arms_noodle_batch_stats)}
for rep in range(2):
    for k, (ov, fn) in cfg.items():
        tr, p = hc.load_tracer("cuda", **ov); hc.trace_arms_noodle_batch = fn
        torch.cuda.synchronize(); t = time.time(); a = hc.trace(cache, tr, p); torch.cuda.synchronize()
        print(rep, k, "ms/crop", round(1000 * (time.time() - t) / len(cache), 1), "walkers->arms", sum(len(v) for v in a.values()), flush=True)
