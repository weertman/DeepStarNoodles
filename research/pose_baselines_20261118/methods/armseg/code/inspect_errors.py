#!/usr/bin/env python3
"""Render worst val crops (GT green, predictions red). inspect_errors.py preds.json out.png [stratum: all|37|812|13]"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, "/workspace/pb/core_snapshot")
from deepstarnoodles.evaluate_decode import match_arms
PB = Path("/workspace/pb")
rows = [json.loads(l) for l in open(PB / "data/val.jsonl")]
pred = json.load(open(sys.argv[1])); st = sys.argv[3] if len(sys.argv) > 3 else "all"
sel = []
tot = np.zeros(3)
for r in rows:
    n = len(r["arms_gt"])
    if st == "37" and n > 7 or st == "812" and not 8 <= n <= 12 or st == "13" and n < 13:
        continue
    gt = [np.asarray(g, np.float32) for g in r["arms_gt"]]
    dec = [np.asarray(d, np.float32) for d in pred[r["uid"]] if len(d) >= 2]
    m = match_arms(dec, gt, 8.0); tot += [m["tp"], m["fp"], m["fn"]]
    sel.append((m["fp"] + m["fn"], r, m, len(dec)))
sel.sort(key=lambda x: -x[0])
print("crops", len(sel), "tp fp fn", tot)
ims = []
for e, r, m, nd in sel[:6]:
    im = Image.open(PB / "data" / r["image"]).convert("RGB"); d = ImageDraw.Draw(im)
    for g in r["arms_gt"]:
        d.line([tuple(p) for p in g], fill=(0, 255, 0), width=2)
    for p in pred[r["uid"]]:
        d.line([tuple(q) for q in p], fill=(255, 0, 0), width=1)
    for poly in r.get("ignore", []):
        d.polygon([tuple(p) for p in poly], outline=(0, 128, 255))
    print(r["uid"], r["source_family"], "gt", len(r["arms_gt"]), "pred", nd, "tp fp fn", m["tp"], m["fp"], m["fn"])
    ims.append(im)
c = Image.new("RGB", (1536, 1024))
for k, im in enumerate(ims):
    c.paste(im, ((k % 3) * 512, (k // 3) * 512))
c.save(sys.argv[2])
