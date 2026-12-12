"""Where do the two studies put each arm's top-down anchor, on the val split (512 px)?

August study: anchor_part null -> sleap-nn uses the mean of the 20 nodes (generate_centroids fallback).
Campaign: anchor node n4 of an 8-node chain = the point 4/7 of the arc length from the base.
Reports distance of the anchor to its own arm, whether it is nearer to another arm, and how close
anchors of different arms are (a centroid confmap with Gaussian sigma s merges two peaks closer than ~2 s).
"""
import json

import numpy as np

from common import B, load_old_manifest, resample


def point_at(poly, frac):
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))])
    t = frac * s[-1]
    return np.array([np.interp(t, s, poly[:, 0]), np.interp(t, s, poly[:, 1])])


def main():
    frames = load_old_manifest()
    out = {}
    recs = {"mean20": [], "n4of8": []}
    sep = {"mean20": [], "n4of8": []}
    for f in frames:
        sc = np.array([512.0 / f["width"], 512.0 / f["height"]])
        arms = [np.asarray(i["points"], float) * sc for i in f["instances"]]
        dense = [resample(a, 1.0) for a in arms]
        anchors = {"mean20": [a.mean(0) for a in arms], "n4of8": [point_at(d, 4 / 7) for d in dense]}
        for k, A in anchors.items():
            for i, p in enumerate(A):
                d_own = np.linalg.norm(dense[i] - p, axis=1).min()
                d_oth = min([np.linalg.norm(dense[j] - p, axis=1).min() for j in range(len(dense)) if j != i] or [np.inf])
                recs[k].append((d_own, d_oth, len(arms)))
            A = np.array(A)
            if len(A) > 1:
                D = np.linalg.norm(A[:, None] - A[None], axis=-1) + np.eye(len(A)) * 1e9
                sep[k] += list(D.min(1))
    for k in recs:
        r = np.array(recs[k])
        s = np.array(sep[k])
        out[k] = {"arms": len(r),
                  "anchor_to_own_arm_px_median": round(float(np.median(r[:, 0])), 2),
                  "anchor_to_own_arm_px_p90": round(float(np.percentile(r[:, 0], 90)), 2),
                  "frac_anchor_off_own_arm_gt5px": round(float((r[:, 0] > 5).mean()), 4),
                  "frac_anchor_off_own_arm_gt10px": round(float((r[:, 0] > 10).mean()), 4),
                  "frac_anchor_nearer_another_arm": round(float((r[:, 1] < r[:, 0]).mean()), 4),
                  "nearest_other_anchor_px_median": round(float(np.median(s)), 2),
                  "frac_nearest_other_anchor_lt10px": round(float((s < 10).mean()), 4),
                  "frac_nearest_other_anchor_lt20px": round(float((s < 20).mean()), 4),
                  "frac_nearest_other_anchor_lt8px": round(float((s < 8).mean()), 4)}
    print(json.dumps(out, indent=1))
    (B / "analysis" / "sleap_history" / "anchor_geometry_val.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
