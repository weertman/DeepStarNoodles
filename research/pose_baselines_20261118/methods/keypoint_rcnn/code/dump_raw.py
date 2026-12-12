#!/usr/bin/env python
"""Raw val detections of a checkpoint, optionally with flip TTA:  python dump_raw.py ckpt out.pt [n_views] [fuse_dist] [score_thresh]"""
import sys
from pathlib import Path
import cv2, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import build_model, load_rows, raw_detections_tta  # noqa: E402
PB = Path("/workspace/pb")
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
nv = int(sys.argv[3]) if len(sys.argv) > 3 else 1; fd = float(sys.argv[4]) if len(sys.argv) > 4 else 10.0
torch.cuda.set_per_process_memory_fraction(0.2)
m = build_model(**dict(ck["cfg"], pretrained=False)); m.load_state_dict(ck["model"]); m.cuda().eval()
m.roi_heads.score_thresh = float(sys.argv[5]) if len(sys.argv) > 5 else 0.05   # fewer ROIs through the per-ROI keypoint decode
rows = load_rows(PB / "data", "val")
imgs = [cv2.cvtColor(cv2.imread(str(PB / "data" / r["image"])), cv2.COLOR_BGR2RGB) for r in rows]
raw = []
for i in range(0, len(imgs), 8):
    raw += raw_detections_tta(m, imgs[i:i + 8], "cuda", nv, fd)
torch.save(raw, sys.argv[2]); print("saved", len(raw))
