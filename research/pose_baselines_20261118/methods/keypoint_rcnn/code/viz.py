#!/usr/bin/env python
"""Draw val predictions (red, base dot) vs arms_gt (green, base dot) for a few crops.  val only.
    python viz.py preds.json outdir n [seed]"""
import json, sys, os
from pathlib import Path
import cv2, numpy as np
PB = Path("/workspace/pb")
preds = json.load(open(sys.argv[1])); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
rows = [json.loads(l) for l in open(PB / "data/val.jsonl")]
rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 0)
for i in rng.choice(len(rows), int(sys.argv[3]), replace=False):
    r = rows[i]; im = cv2.imread(str(PB / "data" / r["image"]))
    im = cv2.resize(im, (1024, 1024)); g = im.copy()
    for a in r["arms_gt"]:
        a = (np.asarray(a) * 2).astype(np.int32); cv2.polylines(g, [a], False, (0, 255, 0), 2); cv2.circle(g, tuple(a[0]), 5, (0, 255, 0), -1)
    for a in preds[r["uid"]]:
        a = (np.asarray(a) * 2).astype(np.int32); cv2.polylines(g, [a], False, (0, 0, 255), 2); cv2.circle(g, tuple(a[0]), 5, (0, 0, 255), -1)
        for p in a: cv2.circle(g, tuple(p), 3, (0, 200, 255), -1)
    cv2.putText(g, f"{r['uid']} gt {len(r['arms_gt'])} pred {len(preds[r['uid']])}", (10, 30), 0, 0.9, (255, 255, 255), 2)
    cv2.imwrite(str(out / f"{i:03d}.jpg"), np.concatenate([im, g], 1)[::2, ::2], [cv2.IMWRITE_JPEG_QUALITY, 85])
