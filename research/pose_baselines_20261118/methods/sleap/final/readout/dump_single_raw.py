# dump all n4 single-pass arms (no threshold/dedup) with score, nodes, peaks for an offline threshold sweep
import json, sys, importlib.util
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, "/workspace/pb/methods/sleap/final")
spec = importlib.util.spec_from_file_location("ps", "/workspace/pb/methods/sleap/final/predictor_single.py")
ps = importlib.util.module_from_spec(spec); spec.loader.exec_module(ps)
cfg = json.load(open(sys.argv[1])); P = ps.Predictor("cuda", **cfg)
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
out = {}
for i in range(0, len(rows), 8):
    b = rows[i:i+8]
    imgs = np.stack([np.asarray(Image.open("/workspace/pb/data/" + r["image"]).convert("RGB")) for r in b])
    with __import__("torch").inference_mode():
        res = P.a.scored(imgs, None)
    for r, arms in zip(b, res):
        out[r["uid"]] = [{"s": s, "k": np.nan_to_num(k, nan=-1).round(3).tolist(), "p": np.asarray(p).round(4).tolist()} for s, _, k, p in arms]
json.dump(out, open(sys.argv[2], "w"))
print("done", len(out))
