"""Paired bootstrap over split_group_id on val: filtered ours vs YOLO26s-pose base and vs ours base (F1@8, F1@4)."""
import sys, json
sys.path.insert(0, "$CAMPAIGN/ours_hc/lenses/shape")
import numpy as np
from common import load_arms, hc, HERE
arms = load_arms("val"); va = np.load(HERE / "dsfast_val.npz"); p = np.load(HERE / "pval_fast_y4.npy"); tau = 0.4613
keep = {}
for u, k, pp in zip(va["uid"], va["k"], p):
    if pp >= tau: keep.setdefault(u, []).append(int(k))
Y = json.load(open("$CAMPAIGN/methods/yolo_pose/final/val_preds_base.json"))
M = {"ours_base": {u: [a["polyline"] for a in v] for u, v in arms.items()},
     "ours_filtered": {u: [arms[u][k]["polyline"] for k in keep.get(u, [])] for u in arms},
     "yolo_base": {u: Y.get(u, []) for u in arms}}
rows = hc.rows("val"); groups = sorted({r["split_group_id"] for r in rows}); gi = {g: i for i, g in enumerate(groups)}
C = {}
for name, P in M.items():
    c = np.zeros((len(groups), 2, 3))
    for r in rows:
        gt = [np.asarray(g, float) for g in r["arms_gt"]]
        dec = [np.asarray(d, float).reshape(-1, 2) for d in P[r["uid"]]]; dec = [d for d in dec if len(d) >= 2]
        c[gi[r["split_group_id"]]] += np.array(hc._match(dec, gt, (4, 8)))
    C[name] = c
def f1(c):  # c (..., 3) tp fp fn
    return 2 * c[..., 0] / np.maximum(2 * c[..., 0] + c[..., 1] + c[..., 2], 1)
rng = np.random.default_rng(20261120); idx = rng.integers(0, len(groups), (2000, len(groups)))
out = {}
for name in M:
    out[name] = {f"f1_{t}": float(f1(C[name].sum(0))[k]) for k, t in enumerate((4, 8))}
for a, b in [("ours_filtered", "yolo_base"), ("ours_filtered", "ours_base"), ("ours_base", "yolo_base")]:
    for k, t in enumerate((4, 8)):
        da = f1(C[a][idx].sum(1)[:, k]) - f1(C[b][idx].sum(1)[:, k])
        d0 = out[a][f"f1_{t}"] - out[b][f"f1_{t}"]
        out[f"{a}-{b}@{t}"] = dict(delta=round(d0, 4), ci95=[round(float(x), 4) for x in np.percentile(da, [2.5, 97.5])], p_le0=float((da <= 0).mean()))
print(json.dumps(out, indent=1)); json.dump(out, open(HERE / "bootstrap_val.json", "w"), indent=1)
