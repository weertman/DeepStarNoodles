"""Per-crop ring-radius offsets that shrink each crop's human ring 30 % of the way towards its split group's
leave-one-out norm (median r0/Rt of the other frames x this crop's tip radius Rt), clipped to +-6 px. The 30 % is the
fraction of the between-frame deviation that the held-out Hydra treats as annotator noise on val (groupcheck.json).
    python groupshrink.py train|val out.json [k]"""
import json, sys, collections, numpy as np
from geom import B, crop_geometry
split, out = sys.argv[1], sys.argv[2]; k = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
rows = [json.loads(l) for l in open(B / "data" / f"{split}.jsonl")]
rec, G = {}, collections.defaultdict(list)
for r in rows:
    if len(r["arms_raw"]) < 4: continue
    g = crop_geometry(r)
    if g["coef"][0] <= 2: continue
    Rt = np.median(np.linalg.norm(np.array([a[-1] for a in g["arms"]]) - g["c"], axis=1))
    rec[r["uid"]] = (g["coef"][0], Rt); G[r["split_group_id"]].append(r["uid"])
offs = {}
for grp, us in G.items():
    if len(us) < 3: continue
    q = np.array([rec[u][0] / rec[u][1] for u in us])
    for j, u in enumerate(us):
        dh = rec[u][0] - np.median(np.delete(q, j)) * rec[u][1]
        offs[u] = float(np.clip(-k * dh, -6, 6))
v = np.array(list(offs.values())); print(split, "crops with offset", len(offs), "|offset| median", np.median(np.abs(v)).round(2), "p90", np.percentile(np.abs(v), 90).round(2))
json.dump(offs, open(out, "w"))
