"""Trace a split with tracer param overrides and pickle the raw arm dicts (no built-in dedup unless asked).
usage: dump.py SPLIT TAG '{"suppress_duplicates": false, ...}'"""
import sys, json, time, pickle
sys.path.insert(0, "$CAMPAIGN/ours_hc"); sys.path.insert(0, "$CAMPAIGN/ours_hc/lenses/rescore")
import hc, torch, my_tracer
split, tag, ov = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
torch.set_num_threads(8)
cache = hc.load_cache(split)
tracer, params = hc.load_tracer("cuda", **ov)
t = time.time(); hc.trace_arms_noodle_batch = my_tracer.trace_arms_noodle_batch_stats; arms = hc.trace(cache, tracer, params); dt = time.time() - t
out = {u: [{k: (v.astype("float32") if hasattr(v, "astype") else v) for k, v in a.items()} for a in al] for u, al in arms.items()}
pickle.dump(out, open(f"$CAMPAIGN/ours_hc/lenses/rescore/dumps/{split}_{tag}.pkl", "wb"))
n = sum(len(v) for v in arms.values())
print(split, tag, ov, "arms", n, "sec", round(dt, 1), "ms/crop", round(1000 * dt / len(cache), 1))
if split == "val": print(hc.score({u: [a["polyline"] for a in v] for u, v in arms.items()}))
