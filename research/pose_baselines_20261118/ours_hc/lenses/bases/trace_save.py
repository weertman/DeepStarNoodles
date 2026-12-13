"""Trace a split with tracer param overrides and pickle the raw arm dicts.
usage: trace_save.py SPLIT NAME '{"base_state_threshold": 0.3}'
"""
import sys, json, pickle, time
from pathlib import Path
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import torch; torch.set_num_threads(8)
import hc
split, name = sys.argv[1], sys.argv[2]
ov = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
out = Path(__file__).parent / "traces" / f"{split}_{name}.pkl"
cache = hc.load_cache(split)
tracer, params = hc.load_tracer("cuda", **ov)
t = time.time(); arms = hc.trace(cache, tracer, params); dt = time.time() - t
pickle.dump({"arms": arms, "params": ov, "sec": dt}, open(out, "wb"))
preds = {u: [a["polyline"] for a in v] for u, v in arms.items()}
s = hc.score(preds, split=split) if split == "val" else {}
print(json.dumps({"split": split, "name": name, "ov": ov, "sec": round(dt, 1), **s}))
