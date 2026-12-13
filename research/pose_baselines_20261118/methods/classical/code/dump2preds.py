"""Round 4: write an official prediction file from a val candidate dump + trace classifier (select = greedy NMS).
python dump2preds.py VAL_DUMP CLF[,CLF2,...] THR OUT.json [nms_frac nms_r]   (several CLFs: mean score = bagging)"""
import json, pickle, sys
import numpy as np
sys.path.insert(0, '.')
from trace_ctx import select
V = pickle.load(open(sys.argv[1], "rb")); clfs = [pickle.load(open(p, "rb"))["clf"] for p in sys.argv[2].split(",")]
thr = float(sys.argv[3]); nf = float(sys.argv[5]) if len(sys.argv) > 5 else 0.3; nr = int(sys.argv[6]) if len(sys.argv) > 6 else 3
out = {}
for d in V:
    s = np.mean([c.predict_proba(d["F"])[:, 1] for c in clfs], 0) if len(d["F"]) else np.zeros(0)
    out[d["uid"]] = [np.round(np.asarray(q, np.float64), 2).tolist() for q in select(d, s, thr, nf, nr) if len(q) >= 2]
json.dump(out, open(sys.argv[4], "w"))
print(len(out), "crops", sum(len(v) for v in out.values()), "arms")
