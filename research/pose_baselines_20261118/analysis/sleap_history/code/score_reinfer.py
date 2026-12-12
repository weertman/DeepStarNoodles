"""Score the CPU re-inference of the August 2026 top-down models (val) with the harness rule, under the
August decoding (node peak >= 0.2, nothing else) and under the campaign-style post-processing
(lower node threshold, polyline through visible nodes, >= 3 nodes, instance-score filter, 6 px dedup)."""
import json
import sys
from pathlib import Path

import numpy as np
import sleap_io as sio

from common import B, harness_score, load_old_manifest, load_val, map_old_to_uid

R = B / "analysis" / "sleap_history" / "reinfer"


def sym_mean_nn(a, b):
    D = np.linalg.norm(a[:, None] - b[None], axis=-1)
    return 0.5 * (D.min(1).mean() + D.min(0).mean())


def load(slp, uid_of, sizes, to512):
    labels = sio.load_slp(str(slp))
    out = {}
    for lf in labels.labeled_frames:
        fn = lf.video.filename
        fn = fn[lf.frame_idx] if isinstance(fn, list) else fn
        key = str(Path(fn).resolve())
        uid = uid_of.get(key, (None,))[0]
        if uid is None:
            continue
        w, h = sizes[key]
        s = np.array([512.0 / w, 512.0 / h]) if to512 else np.ones(2)
        for inst in lf.predicted_instances:
            pts = inst.numpy(scores=True)  # (20, 3) x, y, score
            out.setdefault(uid, []).append((float(inst.score), pts[:, :2] * s, np.nan_to_num(pts[:, 2])))
    return out


def decode(raw, thr, min_nodes, min_score, dedup, cen_min=0.0):
    preds = {}
    for uid, insts in raw.items():
        cands = []
        for sc, xy, ps in insts:
            if sc < cen_min:
                continue
            vis = (ps >= thr) & np.isfinite(xy).all(1)
            if vis.sum() < max(min_nodes, 2):
                continue
            cands.append((sc * ps[vis].mean(), xy[vis]))
        cands = [c for c in cands if c[0] >= min_score]
        cands.sort(key=lambda c: -c[0])
        kept = []
        for sc, poly in cands:
            if dedup and any(sym_mean_nn(poly, k) < dedup for k in kept):
                continue
            kept.append(poly)
        preds[uid] = kept
    return preds


def main():
    rows = load_val()
    frames = load_old_manifest()
    uid_of = map_old_to_uid(rows, frames)
    res = {}
    for src in sys.argv[1:]:
        m = json.load(open(f"$HOME/Documents/DeepNoodleTracker/runs/sleap_noodle_benchmark/{src}/validation.manifest.json"))["frames"]
        # the 512 dataset's .slp references the materialised PNGs; map them back to the original image path
        key_map = {}
        for f in m:
            orig = str(Path(f["image_path"]).resolve())
            key_map[str(Path(f.get("model_image_path", f["image_path"])).resolve())] = orig
        u2 = {k: uid_of[v] for k, v in key_map.items()}
        sizes = {k: next((ff["width"], ff["height"]) for ff in frames if str(Path(ff["image_path"]).resolve()) == v)
                 for k, v in key_map.items()}
        raw = load(R / f"val_topdown_{src}_pt005.slp", u2, sizes, to512=(src == "dataset"))
        r = {"august_decoding_centroid0.2_node0.2_visible_node_polyline": harness_score(decode(raw, 0.2, 2, 0.0, 0, cen_min=0.2), rows),
             "node0.05_centroid0.05_no_filter": harness_score(decode(raw, 0.05, 2, 0.0, 0), rows)}
        grid = []
        for thr in (0.05, 0.1, 0.2):
            for mn in (3, 6):
                for ms in (0.0, 0.1, 0.2, 0.3):
                    for dd in (0, 6):
                        sc = harness_score(decode(raw, thr, mn, ms, dd), rows)
                        grid.append({"thr": thr, "min_nodes": mn, "min_score": ms, "dedup_px": dd, **sc})
        grid.sort(key=lambda g: -g["f1"])
        r["best_campaign_style_postproc_on_val"] = grid[0]
        r["best_at_thr0.2"] = next(g for g in grid if g["thr"] == 0.2)
        r["top5"] = grid[:5]
        res[src] = r
        print(src, json.dumps({k: v for k, v in r.items() if k != "top5"}))
    (B / "analysis" / "sleap_history" / "reinfer_val_scores.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
