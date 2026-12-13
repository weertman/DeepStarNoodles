import json, sys, importlib.util, numpy as np
from PIL import Image
spec = importlib.util.spec_from_file_location("p", "/workspace/pb/bench/ours_fast/ours_fast_predictor.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
p = m.Predictor("cuda", **json.load(open("/workspace/pb/bench/ours_fast/ours_fast_pod.json")))
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
c0 = p.rollout.captures
for r in rows: p.predict([np.asarray(Image.open("/workspace/pb/data/" + r["image"]).convert("RGB"))])
print(json.dumps({"captures_after_prewarm": c0, "captures_after_val": p.rollout.captures, "evictions": p.rollout.evictions, "hydra_graph": p.hydra_graph.summary()}))
