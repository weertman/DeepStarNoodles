"""Cross-score: the August 2026 SLEAP study's saved validation predictions under the harness rule, and the
campaign's predictions (SLEAP base, ours) under the August study's rule. Validation split only."""
import ast
import json
from pathlib import Path

import numpy as np

from common import B, OLD, harness_score, load_old_manifest, load_val, map_old_to_uid, old_rule_score

OUT = B / "analysis" / "sleap_history"


def parse(v):
    if isinstance(v, str):
        v = v.replace("nan", "None")
        return ast.literal_eval(v)
    return v


def load_old_noodles(path, frames, uid_of):
    size = {str(Path(f["image_path"]).resolve()): (f["width"], f["height"]) for f in frames}
    d = json.load(open(path))
    curves, nodes, stats = {}, {}, {"instances": 0, "visible_nodes": [], "complete": 0, "segments": []}
    for rec in d["records"]:
        key = str(Path(rec["video_filename"]).resolve())
        uid = uid_of[key][0]
        w, h = size[key]
        s = np.array([512.0 / w, 512.0 / h])
        segs = parse(rec["segments"]) or []
        vis = np.asarray(parse(rec["raw_visible"]), bool)
        raw = np.array([[np.nan, np.nan] if p[0] is None else p for p in parse(rec["raw_points"])], float)
        stats["instances"] += 1
        stats["visible_nodes"].append(int(vis.sum()))
        stats["segments"].append(len(segs))
        stats["complete"] += parse(rec["complete"]) in (True, "True")
        if segs:
            seg = max(segs, key=lambda it: len(it["curve"]))
            c = np.asarray(seg["curve"], float)
            if len(c) >= 2:
                curves.setdefault(uid, []).append(c * s)
        if vis.sum() >= 2:
            nodes.setdefault(uid, []).append(raw[vis] * s)
    vn = np.array(stats["visible_nodes"])
    summ = {"instances": stats["instances"], "mean_visible_nodes_of_20": round(float(vn.mean()), 2),
            "frac_instances_ge_15_visible": round(float((vn >= 15).mean()), 4),
            "frac_instances_le_5_visible": round(float((vn <= 5).mean()), 4),
            "frac_complete": round(stats["complete"] / max(stats["instances"], 1), 4),
            "frac_multi_segment": round(float((np.array(stats["segments"]) > 1).mean()), 4)}
    return curves, nodes, summ


def main():
    rows = load_val()
    frames = load_old_manifest()
    uid_of = map_old_to_uid(rows, frames)
    dists = np.array([v[1] for v in uid_of.values()])
    res = {"mapping": {"old_frames": len(frames), "mapped": int(sum(v[0] is not None for v in uid_of.values())),
                       "unique_uids": len({v[0] for v in uid_of.values()}),
                       "max_base_point_mismatch_px": round(float(dists.max()), 3),
                       "frames_mismatch_gt_1px": int((dists > 1).sum())}}
    ev = OLD / "evaluation_20ep"
    for name, path in [("aug_topdown_thr0.0", ev / "validation_topdown" / "threshold_0.000_noodles.json"),
                       ("aug_bottomup_tuned_thr0.4", ev / "validation_bottomup_tuned" / "threshold_0.400_noodles.json")]:
        curves, nodes, summ = load_old_noodles(path, frames, uid_of)
        res[name] = {"instance_stats": summ,
                     "old_rule_primary_curve": old_rule_score(curves, frames, uid_of),
                     "harness_rule_primary_curve": harness_score(curves, rows),
                     "harness_rule_visible_nodes_polyline": harness_score(nodes, rows)}
        print(name, json.dumps(res[name]))
    for name, path in [("campaign_sleap_base", B / "methods/sleap/final/val_preds_base.json"),
                       ("campaign_sleap_frozen", B / "methods/sleap/final/val_preds.json"),
                       ("ours_base", B / "ours_fast/val_preds_base.json")]:
        p = json.load(open(path))
        p = {k: [np.asarray(a, float) for a in v] for k, v in p.items()}
        res[name] = {"harness_rule": harness_score(p, rows), "old_rule": old_rule_score(p, frames, uid_of),
                     "old_rule_pred_resampled_2px": old_rule_score(p, frames, uid_of, densify=True)}
        print(name, json.dumps(res[name]))
    (OUT / "rescore_val.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
