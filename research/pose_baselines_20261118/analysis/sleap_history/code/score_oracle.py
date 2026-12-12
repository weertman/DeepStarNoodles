"""Stage-wise ceilings of the August 2026 top-down models on val (harness rule):
(1) the centered-instance model on crops around ground-truth centroids (mean of the 20 nodes), i.e. the
    second stage with perfect anchors (the campaign's code/oracle.py gtcen measures the same for its CIs);
(2) anchor recall/precision of the centroid model against the ground-truth anchors (mean of 20 nodes)."""
import json
from pathlib import Path

import numpy as np
import sleap_io as sio
from scipy.optimize import linear_sum_assignment

from common import B, OLD, harness_score, load_old_manifest, load_val, map_old_to_uid
from score_reinfer import decode, load

R = B / "analysis" / "sleap_history" / "reinfer"


def main():
    rows = load_val()
    frames = load_old_manifest()
    uid_of = map_old_to_uid(rows, frames)
    m = json.load(open(OLD / "dataset_512" / "validation.manifest.json"))["frames"]
    key_map = {str(Path(f["model_image_path"]).resolve()): str(Path(f["image_path"]).resolve()) for f in m}
    u2 = {k: uid_of[v] for k, v in key_map.items()}
    sizes = {k: (512, 512) for k in key_map}
    res = {}
    raw = load(R / "val_ci_gtcentroid_pt005.slp", u2, sizes, to512=False)
    res["ci_with_gt_centroids"] = {f"node_thr_{t}": harness_score(decode(raw, t, 2, 0.0, 0), rows) for t in (0.05, 0.1, 0.2)}
    print(json.dumps(res["ci_with_gt_centroids"]))
    cen_path = R / "val_centroid_only_pt005.slp"
    if cen_path.exists():
        labels = sio.load_slp(str(cen_path))
        gt = {str(Path(f["model_image_path"]).resolve()): np.array([np.asarray(i["points"]).mean(0) * 512.0 / f["width"]
              for i in f2["instances"]]).reshape(-1, 2) for f, f2 in zip(m, m)}
        out = {}
        for thr in (0.05, 0.1, 0.2):
            hit10 = hit20 = n_pred = n_gt = 0
            for lf in labels.labeled_frames:
                fn = lf.video.filename
                fn = fn[lf.frame_idx] if isinstance(fn, list) else fn
                g = gt[str(Path(fn).resolve())]
                p = []
                for inst in lf.predicted_instances:
                    a = inst.numpy(scores=True)
                    ok = np.isfinite(a[:, :2]).all(1)
                    if ok.any() and float(inst.score) >= thr:
                        p.append(a[ok, :2].mean(0))
                p = np.array(p).reshape(-1, 2)
                n_pred += len(p); n_gt += len(g)
                if len(p) and len(g):
                    D = np.linalg.norm(p[:, None] - g[None], axis=-1)
                    ri, ci = linear_sum_assignment(D)
                    hit10 += int((D[ri, ci] <= 10).sum()); hit20 += int((D[ri, ci] <= 20).sum())
            out[f"thr_{thr}"] = {"anchors_pred": n_pred, "anchors_gt": n_gt, "R@10": round(hit10 / n_gt, 4),
                                 "R@20": round(hit20 / n_gt, 4), "P@10": round(hit10 / max(n_pred, 1), 4)}
        res["centroid_anchor_detection"] = out
        print(json.dumps(out))
    (B / "analysis" / "sleap_history" / "oracle_val_scores.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
