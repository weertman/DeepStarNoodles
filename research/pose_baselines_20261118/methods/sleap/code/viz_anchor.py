#!/usr/bin/env python3
"""viz_anchor.py <centroid_dir> <preds.json> <out_dir> [n]: on low-res val crops (orig < 300 px) with the most missed
arms, draw GT arms (yellow = missed, green = matched), GT n4 anchors (white), centroid peaks (red, radius = 10 px)."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, "/workspace/pb/core_snapshot"); sys.path.insert(0, str(Path(__file__).resolve().parent))
from deepstarnoodles.evaluate_decode import match_arms
from convert import resample
from sleap_nn.inference.predictor import Predictor as SP
from loguru import logger; logger.disable("sleap_nn")
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
pred = json.load(open(sys.argv[2])); out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True); n = int(sys.argv[4]) if len(sys.argv) > 4 else 8
cand = []
for r in rows:
    if max(r["orig_size"]) >= 300: continue
    P_ = [np.asarray(p, np.float32) for p in pred[r["uid"]] if len(p) >= 2]; G = [np.asarray(g, np.float32) for g in r["arms_gt"]]
    m = match_arms(P_, G, 8.0); cand.append((m["fn"], r, P_, G, m))
cand.sort(key=lambda x: -x[0]); cand = cand[:n]
sp = SP.from_model_paths([sys.argv[1]], device="cuda", batch_size=1, peak_threshold=0.05)
for fn, r, P_, G, m in cand:
    im0 = np.asarray(Image.open("/workspace/pb/data/" + r["image"]).convert("RGB"))
    o = list(sp.predict(im0[None], make_labels=False))[0]
    c = o.pred_centroids.detach().float().cpu().numpy()[0]; c = c[np.isfinite(c).all(1)]
    im = Image.fromarray(im0).resize((1024, 1024)); d = ImageDraw.Draw(im)
    mg = {gi for pi, gi, _ in m["matches"]}
    for gi, g in enumerate(G):
        d.line([tuple(2 * q) for q in g], fill=(0, 255, 0) if gi in mg else (255, 255, 0), width=3)
    for arm in r["arms_raw"]:
        a = resample(arm, 8)[4]; d.ellipse([2 * a[0] - 5, 2 * a[1] - 5, 2 * a[0] + 5, 2 * a[1] + 5], fill=(255, 255, 255))
    for q in c:
        d.ellipse([2 * q[0] - 20, 2 * q[1] - 20, 2 * q[0] + 20, 2 * q[1] + 20], outline=(255, 0, 0), width=2)
        d.ellipse([2 * q[0] - 3, 2 * q[1] - 3, 2 * q[0] + 3, 2 * q[1] + 3], fill=(255, 0, 0))
    for p in P_:
        d.line([tuple(2 * q) for q in p], fill=(0, 200, 255), width=1)
    d.text((10, 10), f"{r['uid']} orig {r['orig_size']} gt {len(G)} fn {fn} anchors {len(c)}", fill=(255, 255, 255))
    im.save(out / f"{r['uid']}.jpg", quality=85)
