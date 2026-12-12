#!/usr/bin/env python
"""Predictions JSON from saved raw val detections + post-processing (same postprocess() as predictor.py).
    python make_preds.py raw.pt out.json thr box_nms poly_nms [smooth] [outward 0/1] [base_rel] [vote] [vote_floor] [vote_pw]"""
import json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_rows, postprocess  # noqa: E402
raw = torch.load(sys.argv[1], weights_only=False); rows = load_rows("/workspace/pb/data", "val")
thr, bn, pn = map(float, sys.argv[3:6]); sm = int(sys.argv[6]) if len(sys.argv) > 6 else 0
ow = int(sys.argv[7]) if len(sys.argv) > 7 else 0; br = float(sys.argv[8]) if len(sys.argv) > 8 else 0.0   # center_filter
vt = [float(x) for x in sys.argv[9:12]]; vk = dict(zip(("vote", "vote_floor", "vote_pw"), vt))   # round 8 voting
preds = {r["uid"]: [p.tolist() for p in postprocess(d, score_thr=thr, box_nms=bn, poly_nms=pn, smooth=sm, outward=bool(ow), base_rel=br, **vk)] for r, d in zip(rows, raw)}
Path(sys.argv[2]).write_text(json.dumps(preds)); print(len(preds))
