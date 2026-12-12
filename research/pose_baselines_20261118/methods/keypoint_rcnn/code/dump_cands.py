#!/usr/bin/env python
"""Raw val detections + top-M heatmap candidates per keypoint, for each flip view (mapped back to the original
frame), for offline Viterbi decoding / TTA fusion sweeps.  val only.
    python dump_cands.py ckpt out.pt [score_thresh 0.3] [M 6] [batch 8] [mem_frac 0.12] [n_views 1] [test sizes, e.g. 512,640 (default: the training size)]"""
import sys, time
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import os
from common import set_kp_box_expand, build_model, load_rows, raw_detections, install_kp_decoder, KP_DECODE, _flip_det, S, view_list, view_image, unview_xy  # noqa: E402
PB = Path("/workspace/pb")
A = sys.argv
ck = torch.load(A[1], map_location="cpu", weights_only=False)
st = float(A[3]) if len(A) > 3 else 0.3; M = int(A[4]) if len(A) > 4 else 6
bs = int(A[5]) if len(A) > 5 else 8; mf = float(A[6]) if len(A) > 6 else 0.12; nv = int(A[7]) if len(A) > 7 else 1
torch.cuda.set_per_process_memory_fraction(mf)
m = build_model(**dict(ck["cfg"], pretrained=False)); m.load_state_dict(ck["model"]); m.cuda().eval()
m.roi_heads.score_thresh = st
_ke = os.environ.get("KP_EXPAND") or ck["cfg"].get("kp_expand") or ""   # default: the run's training expansion
if _ke:   # "a,r": test-time keypoint RoI enlargement (common.expand_boxes)
    set_kp_box_expand(m, *[float(v) for v in _ke.split(",")]); print("kp box expand", _ke)
sizes = [int(x) for x in A[8].split(",")] if len(A) > 8 else [ck["cfg"].get("min_size", 512)]
rows = load_rows(PB / "data", "val")
imgs = [cv2.cvtColor(cv2.imread(str(PB / "data" / r["image"])), cv2.COLOR_BGR2RGB) for r in rows]
views, t0 = [], time.time()
for size in sizes:
    m.transform.min_size = (size,); m.transform.max_size = size; ratio = 512.0 / size
    for hf, vf, tr in view_list(nv):   # round 7: nv 8 adds the transposed views (D4)
        install_kp_decoder(M=M, beta=0.0, stash=True)
        raw = []
        for i in range(0, len(imgs), bs):
            ims = [view_image(im, hf, vf, tr) for im in imgs[i:i + bs]]
            raw += [_flip_det(d, hf, vf, tr) for d in raw_detections(m, ims, "cuda")]
        cands = []
        for c in KP_DECODE["stash"]:
            xy = unview_xy(c["xy"].float() * ratio, hf, vf, tr)
            cands.append({"xy": xy.half(), "logp": c["logp"]})
        assert len(cands) == len(raw) and all(len(c["xy"]) == len(d["scores"]) for c, d in zip(cands, raw))
        views.append({"raw": raw, "cands": cands})
torch.cuda.synchronize(); dt = time.time() - t0
torch.save({"views": views}, A[2]); print(f"saved {len(rows)} x {len(views)} views  {len(imgs) * len(views) / dt:.1f} crop-views/s (shared GPU)")
