"""Base-version selection sweep on val (readout step, 2026-11-19).

Base version = ONE trained model's own weights (no soup, no ensemble), run ONCE per crop (tta_views 1, no flips).
For one candidate checkpoint: one val forward pass, keep the raw detections, then grid-search the single-pass
post-processing (score_thr x poly_nms x voting on/off) with the frozen Viterbi decoder, scoring each setting with the
scorer's own match_arms (8 px). Val only. Confirm the chosen setting with run_predictor.py + score.py.

    cd /workspace/pb && methods/keypoint_rcnn/venv/bin/python methods/keypoint_rcnn/final/sweep_base.py \
        --ckpt <last.pt> --out methods/keypoint_rcnn/final/base_sweep/<tag>.json
"""
import argparse, itertools, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PB = Path("/workspace/pb")
sys.path.insert(0, str(PB / "core_snapshot")); sys.path.insert(0, str(HERE))
from deepstarnoodles.evaluate_decode import match_arms  # noqa: E402
from predictor import Predictor  # noqa: E402
from common import raw_detections_tta, postprocess  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True); ap.add_argument("--batch", type=int, default=4)
a = ap.parse_args()
cfg = json.load(open(HERE / "config.json")); cfg.update(tta_views=1, ckpt=a.ckpt, mem_frac=0.1)
P = Predictor("cuda", **cfg)
rows = [json.loads(l) for l in open(PB / "data" / "val.jsonl")]
raw = []
for i in range(0, len(rows), a.batch):
    ims = [np.asarray(Image.open(PB / "data" / r["image"]).convert("RGB")) for r in rows[i:i + a.batch]]
    raw += raw_detections_tta(P.models[0], ims, P.device, 1, cfg["fuse_dist"], P.amp)
print("raw done", len(raw), flush=True)


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


gts = [[np.asarray(g, np.float32) for g in r["arms_gt"]] for r in rows]
res = []
for thr, pn, vote in itertools.product([0.7, 0.75, 0.8, 0.825, 0.85, 0.875, 0.9], [7.0, 8.0, 9.0], [0.0, 9.0]):
    tot = np.zeros(3); groups = defaultdict(lambda: np.zeros(3))
    for r, d, gt in zip(rows, raw, gts):
        pp = dict(P.pp, score_thr=thr, poly_nms=pn, vote=vote, vote_floor=0.6)
        dec = [p.astype(np.float32) for p in postprocess(d, **pp)]
        m = match_arms(dec, gt, 8.0); v = np.array([m["tp"], m["fp"], m["fn"]], float)
        tot += v; groups[r["split_group_id"]] += v
    p, rc, f = prf(*tot); g = float(np.mean([prf(*x)[2] for x in groups.values()]))
    res.append(dict(ckpt=a.ckpt, score_thr=thr, poly_nms=pn, vote=vote, vote_floor=0.6, precision=round(p, 4),
                    recall=round(rc, 4), f1=round(f, 4), group_macro_f1=round(g, 4)))
    print(json.dumps(res[-1]), flush=True)
res.sort(key=lambda x: -x["f1"])
Path(a.out).write_text(json.dumps(res, indent=1))
print("BEST", json.dumps(res[0]))
