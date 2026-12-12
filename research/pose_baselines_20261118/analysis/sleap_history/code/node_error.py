"""Per-node error of the August CI model given ground-truth centroids (val, 512 px), and GT arm lengths."""
import json
from pathlib import Path
import numpy as np
import sleap_io as sio
from scipy.optimize import linear_sum_assignment
from common import B, OLD

R = B / "analysis" / "sleap_history" / "reinfer"
m = json.load(open(OLD / "dataset_512" / "validation.manifest.json"))["frames"]
gt = {str(Path(f["model_image_path"]).resolve()): [np.asarray(i["points"]) * 512.0 / f["width"] for i in f["instances"]] for f in m}
labels = sio.load_slp(str(R / "val_ci_gtcentroid_pt005.slp"))
err = [[] for _ in range(20)]; vis = [[] for _ in range(20)]; lengths = []
for lf in labels.labeled_frames:
    fn = lf.video.filename; fn = fn[lf.frame_idx] if isinstance(fn, list) else fn
    G = gt[str(Path(fn).resolve())]
    P = [inst.numpy(scores=True) for inst in lf.predicted_instances]
    if not P or not G:
        continue
    C = np.array([[np.nanmean(np.where(p[:, 2:3] >= 0.1, np.linalg.norm(p[:, :2] - g, axis=1)[:, None], np.nan)) if (p[:, 2] >= 0.1).any() else 1e6
                   for g in G] for p in P])
    C = np.nan_to_num(C, nan=1e6)
    ri, ci = linear_sum_assignment(C)
    for i, j in zip(ri, ci):
        p, g = P[i], G[j]
        for k in range(20):
            ok = p[k, 2] >= 0.1 and np.isfinite(p[k, :2]).all()
            vis[k].append(ok)
            if ok:
                err[k].append(float(np.linalg.norm(p[k, :2] - g[k])))
for G in gt.values():
    lengths += [float(np.linalg.norm(np.diff(g, axis=0), axis=1).sum()) for g in G]
L = np.array(lengths)
out = {"median_node_error_px": [round(float(np.median(e)), 1) if e else None for e in err],
       "node_visible_frac_thr0.1": [round(float(np.mean(v)), 3) for v in vis],
       "gt_arm_length_px_median": round(float(np.median(L)), 1), "gt_arm_length_px_p90": round(float(np.percentile(L, 90)), 1),
       "frac_arms_longer_than_76px": round(float((L > 76).mean()), 3), "frac_arms_longer_than_156px": round(float((L > 156).mean()), 3)}
print(json.dumps(out))
(B / "analysis" / "sleap_history" / "oracle_node_error_val.json").write_text(json.dumps(out, indent=1))
