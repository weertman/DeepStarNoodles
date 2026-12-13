#!/usr/bin/env python3
"""Render crops with the most near-miss errors: viz_nearmiss.py preds.json out.jpg [n=6] [seed]
GT green (thin), matched preds cyan, unmatched preds red, unmatched GT yellow."""
import json, sys, random
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, "/workspace/pb/core_snapshot")
from deepstarnoodles.evaluate_decode import match_arms
PB = "/workspace/pb/"
rows = [json.loads(l) for l in open(PB + "data/val.jsonl")]
pred = json.load(open(sys.argv[1])); n = int(sys.argv[3]) if len(sys.argv) > 3 else 6
random.seed(int(sys.argv[4]) if len(sys.argv) > 4 else 0)
random.shuffle(rows)
out = []
for r in rows:
    gt = [np.asarray(g, np.float32) for g in r["arms_gt"]]
    dec = [np.asarray(d, np.float32).reshape(-1, 2) for d in pred[r["uid"]] if len(d) >= 2]
    m = match_arms(dec, gt, 8.0)
    if m["fp"] + m["fn"] < 3:
        continue
    md = {i for i, _, _ in m["matches"]}; mg = {j for _, j, _ in m["matches"]}
    im = Image.open(PB + "data/" + r["image"]).convert("RGB"); d = ImageDraw.Draw(im)
    for j, g in enumerate(gt):
        d.line([tuple(p) for p in g], fill=(0, 255, 0) if j in mg else (255, 255, 0), width=3 if j not in mg else 1)
    for i, p in enumerate(dec):
        d.line([tuple(q) for q in p], fill=(0, 200, 255) if i in md else (255, 0, 0), width=1 if i in md else 2)
        if i not in md:
            d.ellipse([p[0][0] - 3, p[0][1] - 3, p[0][0] + 3, p[0][1] + 3], outline=(255, 0, 0))
    d.text((4, 4), f"{r['uid'][:10]} gt{len(gt)} tp{m['tp']} fp{m['fp']} fn{m['fn']}", fill=(255, 255, 255))
    out.append(im)
    if len(out) == n:
        break
c = Image.new("RGB", (512 * 3, 512 * ((n + 2) // 3)))
for k, im in enumerate(out):
    c.paste(im, ((k % 3) * 512, (k // 3) * 512))
c.save(sys.argv[2], quality=85)
