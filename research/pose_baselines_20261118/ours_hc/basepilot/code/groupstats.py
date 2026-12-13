"""Between-frame consistency of the human base ring within a split group (same video / task): the disc's size in the
original frame's pixels should be ~constant across frames of one group, so the ring radius r0 (crop px) * orig/512 should
be too. Writes ../results/group_ring.json (per crop r0, group-predicted r0)."""
import json, numpy as np, collections
from geom import B, crop_geometry
rows = [json.loads(l) for l in open(B / "data/train.jsonl")]
G = collections.defaultdict(list); rec = {}
for r in rows:
    if len(r["arms_raw"]) < 4: continue
    g = crop_geometry(r); s = r["orig_size"][0] / 512.0
    tips = np.array([a[-1] for a in g["arms"]]); Rt = np.median(np.linalg.norm(tips - g["c"], axis=1))
    rec[r["uid"]] = dict(r0=float(g["coef"][0]), s=s, Rt=float(Rt), grp=r["split_group_id"], n=len(g["arms"]))
    G[r["split_group_id"]].append(r["uid"])
sizes = np.array([len(v) for v in G.values()]); print("groups", len(G), "crops/group pct", np.percentile(sizes, [10, 50, 90]), "crops in groups>=3", sizes[sizes >= 3].sum())
dev, devn, rel = [], [], []
for k, us in G.items():
    if len(us) < 3: continue
    ro = np.array([rec[u]["r0"] * rec[u]["s"] for u in us]); med = np.median(ro)
    # leave-one-out median to avoid self-influence
    for i, u in enumerate(us):
        m = np.median(np.delete(ro, i)); pred = m / rec[u]["s"]
        rec[u]["r0_group"] = float(pred); dev.append(rec[u]["r0"] - pred); rel.append(rec[u]["r0"] / pred - 1)
dev = np.array(dev); rel = np.array(rel)
print("within-group ring offset (crop px): sd", dev.std().round(2), "MAD*1.48", (1.4826 * np.median(np.abs(dev))).round(2),
      "pct |d| 50/90", np.percentile(np.abs(dev), [50, 90]).round(2), "relative MAD*1.48", (1.4826 * np.median(np.abs(rel))).round(3))
json.dump(rec, open("../results/group_ring.json", "w"))
