"""Like trace_save.py but uses trace_raw (records raw paths, per-step base prob, final displacement)."""
import sys, json, pickle, time
from pathlib import Path
sys.path.insert(0, "$CAMPAIGN/ours_hc")
sys.path.insert(0, str(Path(__file__).parent))
import torch; torch.set_num_threads(8)
import hc, trace_raw
hc.trace_arms_noodle_batch = trace_raw.trace_arms_noodle_batch
split, name = sys.argv[1], sys.argv[2]
ov = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
trace_raw.BASE_MIN_PROB = ov.pop("BASE_MIN_PROB", None)
cache = hc.load_cache(split)
tracer, params = hc.load_tracer("cuda", **ov)
t = time.time(); arms = hc.trace(cache, tracer, params); dt = time.time() - t
pickle.dump({"arms": arms, "params": ov, "sec": dt}, open(Path(__file__).parent / "traces" / f"{split}_{name}.pkl", "wb"))
preds = {u: [a["polyline"] for a in v] for u, v in arms.items()}
s = hc.score(preds, split=split) if split == "val" else {}
print(json.dumps({"split": split, "name": name, "ov": ov, "sec": round(dt, 1), **s}))
