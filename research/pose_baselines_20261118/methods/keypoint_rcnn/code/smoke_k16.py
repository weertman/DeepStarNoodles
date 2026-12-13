#!/usr/bin/env python
"""Round 8 CPU smoke test: e10 weights loaded into a K=16 model (interpolated keypoint predictor); on a few val crops
the K=16 decoded keypoints should lie on the K=12 polylines.  python smoke_k16.py ckpt [K]"""
import sys
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import build_model, load_resume, load_rows, raw_detections, set_kp_box_expand, dense, polyline_dist  # noqa: E402
torch.set_num_threads(2)
ck = sys.argv[1]; K = int(sys.argv[2]) if len(sys.argv) > 2 else 16
cfg = torch.load(ck, map_location="cpu", weights_only=False)["cfg"]
rows = load_rows("/workspace/pb/data", "val")[:3]
ims = [cv2.cvtColor(cv2.imread("/workspace/pb/data/" + r["image"]), cv2.COLOR_BGR2RGB) for r in rows]
out = {}
for k in (cfg["K"], K):
    m = build_model(**dict(cfg, K=k, pretrained=False)); load_resume(m, ck, k); m.eval(); set_kp_box_expand(m, 0, 0.1)
    m.roi_heads.score_thresh = 0.8
    out[k] = raw_detections(m, ims, "cpu", amp=False)
for a, b in zip(out[cfg["K"]], out[K]):
    n = min(len(a["scores"]), len(b["scores"]))
    d = [polyline_dist(dense(a["keypoints"][i][:, :2]), dense(b["keypoints"][i][:, :2])) for i in range(n)]
    print(f"dets K{cfg['K']} {len(a['scores'])} K{K} {len(b['scores'])}  median poly dist {np.median(d):.2f} px  max {np.max(d):.2f}")
