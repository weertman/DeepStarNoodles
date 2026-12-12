import sys, json, importlib.util, numpy as np
from PIL import Image
pred, cfg = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("method_predictor", pred); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")][:3]
imgs = [np.asarray(Image.open("/workspace/pb/data/" + r["image"]).convert("RGB")) for r in rows]
P = m.Predictor(sys.argv[3] if len(sys.argv) > 3 else "cuda", **json.load(open(cfg)))
out = P.predict(imgs)
print("SMOKE OK", pred.split("/")[-3], [len(o) for o in out], "gt", [len(r["arms_gt"]) for r in rows])
