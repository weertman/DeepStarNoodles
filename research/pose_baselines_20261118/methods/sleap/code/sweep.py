#!/usr/bin/env python3
"""Run the network + grouping once per base config, then sweep post-processing offline on val.

    python sweep.py --base base.json --grid '{"min_score":[0,0.1,0.2],"dedup_px":[0,8]}' --out sweep.jsonl
The scoring replicates harness/score.py (match_arms, 8 px, pooled P/R/F1, group-macro F1); the chosen config
is re-scored with the harness itself afterwards (eval.sh).
"""
import argparse, itertools, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, "/workspace/pb/core_snapshot"); sys.path.insert(0, str(Path(__file__).resolve().parent))
from deepstarnoodles.evaluate_decode import match_arms
import predictor as P

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--grid", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--dump", default=None, help="pickle the raw instances (for union_sweep.py)")
a = ap.parse_args()
base = json.loads(Path(a.base).read_text()); grid = json.loads(a.grid)
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
imgs = [np.asarray(Image.open("/workspace/pb/data/" + r["image"]).convert("RGB")) for r in rows]
pr = P.Predictor("cuda", **base)
raw = []
pr._postprocess = lambda *a: a  # capture raw instances (kps, scores, peaks, groups)
for i in range(0, len(imgs), 16):
    raw += pr._predict_scored(imgs[i:i + 16])
if a.dump:
    import pickle; pickle.dump(raw, open(a.dump, "wb"))


def score(preds):
    tot = np.zeros(3); groups = defaultdict(lambda: np.zeros(3))
    for r, dec in zip(rows, preds):
        gt = [np.asarray(g, np.float32) for g in r["arms_gt"]]
        dec = [np.asarray(d, np.float32) for d in dec if len(d) >= 2]
        m = match_arms(dec, gt, 8.0); v = np.array([m["tp"], m["fp"], m["fn"]], float)
        tot += v; groups[r["split_group_id"]] += v
    f = lambda t: (2 * t[0] / (2 * t[0] + t[1] + t[2])) if t[0] else 0.0
    return dict(precision=round(tot[0] / max(1, tot[0] + tot[1]), 4), recall=round(tot[0] / max(1, tot[0] + tot[2]), 4),
                f1=round(f(tot), 4), group_macro_f1=round(float(np.mean([f(g) for g in groups.values()])), 4))


keys = list(grid)
with open(a.out, "a") as fo:
    for vals in itertools.product(*[grid[k] for k in keys]):
        cfg = dict(zip(keys, vals))
        q = P.Predictor.__new__(P.Predictor)
        q.min_nodes = cfg.get("min_nodes", base.get("min_nodes", 2)); q.min_score = cfg.get("min_score", base.get("min_score"))
        q.min_length = cfg.get("min_length_px", base.get("min_length_px", 0.0)); q.smooth = cfg.get("smooth", base.get("smooth", "none"))
        q.dedup = cfg.get("dedup_px", base.get("dedup_px", 0.0))
        q.merge_frag = cfg.get("merge_frag", base.get("merge_frag", False)); q.merge_tol = cfg.get("merge_tol", base.get("merge_tol", 0.6))
        q.merge_angle = cfg.get("merge_angle", base.get("merge_angle", 60.0))
        q.as_select = cfg.get("as_select", base.get("as_select", "best")); q.score_mode = cfg.get("score_mode", base.get("score_mode", "centroid"))
        preds = [q._dedup(q._postprocess(*r)) for r in raw]
        res = {"base": a.base, **cfg, **score(preds)}
        fo.write(json.dumps(res) + "\n"); print(json.dumps(res), flush=True)
