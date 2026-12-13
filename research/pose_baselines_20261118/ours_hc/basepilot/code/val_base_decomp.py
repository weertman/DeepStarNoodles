"""Diagnostic on VAL predictions already produced by other tracks (no training, no selection): decompose the
human-vs-model base offset into along-axis / lateral components and into per-crop systematic vs within-crop parts.
Model base = mean of 5 independent methods' curve starts (as keypoints/consensus.py) on arms all five match at 8 px."""
import json, sys, numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc/keypoints/code")
sys.path.insert(0, "$CAMPAIGN/ours_hc/basepilot/code")
import kp
from geom import inward_dir, crop_geometry
G = kp.gt(); MM = ["stage1", "yolo_pose", "keypoint_rcnn", "dlc", "sleap"]
Cs = {m: kp.load_curves(m) for m in MM}; Ps = {m: kp.arm_pairs(Cs[m], 8.0) for m in MM}
out = dict(crop=[], along=[], lat=[], gr=[], cr=[])
for ci, u in enumerate(kp.UIDS):
    row = kp.ROWS[ci]
    if len(row["arms_raw"]) < 6: continue
    geo = crop_geometry(row)
    maps = {m: {j: i for i, j, _ in Ps[m][u]} for m in MM}
    for j in set.intersection(*[set(v) for v in maps.values()]):
        pts = np.array([Cs[m][u][maps[m][j]][0] for m in MM]); mu = pts.mean(0)
        arm = np.asarray(row["arms_raw"][j]); g = arm[0]; d = -inward_dir(arm)   # d: distal (towards tip)
        e = mu - g; out["crop"].append(ci); out["along"].append(e @ d); out["lat"].append(e[0] * -d[1] + e[1] * d[0])
        out["gr"].append(np.linalg.norm(g - geo["c"])); out["cr"].append(np.linalg.norm(mu - geo["c"]))
o = {k: np.array(v) for k, v in out.items()}
def decomp(x, crop):
    m = np.array([x[crop == c].mean() for c in crop]); n = np.array([(crop == c).sum() for c in crop])
    keep = n >= 4
    return dict(total_sd=float(x[keep].std()), between_crop_sd=float(m[keep].std()), within_crop_sd=float((x - m)[keep].std()),
                mean=float(x.mean()), median=float(np.median(x)), iqr=[float(v) for v in np.percentile(x, [25, 75])], n=int(keep.sum()))
R = {"along_axis": decomp(o["along"], o["crop"]), "lateral": decomp(o["lat"], o["crop"]),
     "radial_model_minus_human": decomp(o["cr"] - o["gr"], o["crop"])}
for k, v in R.items(): print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items()})
json.dump(R, open("../results/val_base_decomp.json", "w"), indent=1)
