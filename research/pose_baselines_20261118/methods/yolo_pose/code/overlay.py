#!/usr/bin/env python3
"""Draw val predictions vs arms_gt for the worst crops (numpy + PIL only).
python overlay.py <preds.json> <out_dir> [--n 12] [--group 3-7]"""
import json, sys, argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

B = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser(); ap.add_argument("preds"); ap.add_argument("out")
ap.add_argument("--n", type=int, default=12); ap.add_argument("--minf1", type=float, default=-1); ap.add_argument("--group", default="3-7")
a = ap.parse_args()
P = json.load(open(a.preds)); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

def rs(p, step=2.0):
    p = np.asarray(p, float)
    if len(p) < 2: return p
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.arange(0, d[-1] + 1e-9, step)
    return np.c_[np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])]

def ch(a_, b_):
    D = np.linalg.norm(a_[:, None] - b_[None], axis=2)
    return 0.5 * (D.min(1).mean() + D.min(0).mean())

def grp(n):
    return "3-7" if n <= 7 else ("8-12" if n <= 12 else "13+")

rows = []
for line in open(B / "data/val.jsonl"):
    r = json.loads(line); gt = [np.asarray(g) for g in r["arms_gt"]]
    if grp(len(gt)) != a.group and a.group != "all": continue
    pr = [rs(p) for p in P.get(r["uid"], []) if len(p) >= 2]
    g2 = [rs(g) for g in gt]
    pairs = sorted((ch(p, g), i, j) for i, p in enumerate(pr) for j, g in enumerate(g2))
    ui, uj, m = set(), set(), []
    for d, i, j in pairs:
        if d > 8: break
        if i in ui or j in uj: continue
        ui.add(i); uj.add(j); m.append((i, j))
    tp = len(m); fp = len(pr) - tp; fn = len(gt) - tp
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    rows.append((f1, r, pr, g2, ui, uj, tp, fp, fn))
rows = [x for x in rows if x[0] >= a.minf1]; rows.sort(key=lambda x: x[0])
for k, (f1, r, pr, g2, ui, uj, tp, fp, fn) in enumerate(rows[:a.n]):
    im = Image.open(B / "data" / r["image"]).convert("RGB")
    can = Image.new("RGB", (1024, 512)); can.paste(im, (0, 0)); can.paste(im, (512, 0))
    dr = ImageDraw.Draw(can)
    for j, g in enumerate(g2):
        dr.line([tuple(x) for x in g], fill=(0, 255, 0) if j in uj else (255, 0, 255), width=2)
        dr.ellipse([g[0][0]-3, g[0][1]-3, g[0][0]+3, g[0][1]+3], outline=(255, 255, 255))
    for i, p in enumerate(pr):
        pts = [(x + 512, y) for x, y in p]
        dr.line(pts, fill=(0, 200, 255) if i in ui else (255, 60, 0), width=2)
        dr.ellipse([pts[0][0]-3, pts[0][1]-3, pts[0][0]+3, pts[0][1]+3], outline=(255, 255, 255))
    dr.text((4, 4), f"{r['uid']} {r['source_family']} GT{len(g2)} tp{tp} fp{fp} fn{fn}", fill=(255, 255, 0))
    can.save(out / f"{k:02d}_{r['uid']}.jpg", quality=85)
    print(f"{k:02d} {r['uid']} {r['source_family']} f1={f1:.2f} tp{tp} fp{fp} fn{fn}")
