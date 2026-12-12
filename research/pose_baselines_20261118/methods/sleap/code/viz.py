#!/usr/bin/env python3
"""viz.py <preds.json> <out_dir> [n]: draw GT (green=matched, yellow=missed) and preds (cyan=matched, red=FP) on the worst val crops."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
B = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(B / "core_snapshot"))
from deepstarnoodles.evaluate_decode import match_arms
rows = [json.loads(l) for l in open(B / "data/val.jsonl")]
pred = json.load(open(sys.argv[1])); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
sc = []
for r in rows:
    P = [np.asarray(p, np.float32) for p in pred[r["uid"]] if len(p) >= 2]; G = [np.asarray(g, np.float32) for g in r["arms_gt"]]
    m = match_arms(P, G, 8.0); f = 2 * m["tp"] / max(1, 2 * m["tp"] + m["fp"] + m["fn"]); sc.append((f, r, P, G, m))
sc.sort(key=lambda x: x[0])
pick = sc[:n // 2] + sc[len(sc) // 2: len(sc) // 2 + n // 2]
for f, r, P, G, m in pick:
    im = Image.open(B / "data" / r["image"]).convert("RGB").resize((1024, 1024)); d = ImageDraw.Draw(im)
    mp = {pi for pi, gi, _ in m["matches"]}; mg = {gi for pi, gi, _ in m["matches"]}
    for gi, g in enumerate(G):
        d.line([tuple(2 * q) for q in g], fill=(0, 255, 0) if gi in mg else (255, 255, 0), width=5)
    for pi, p in enumerate(P):
        c = (0, 200, 255) if pi in mp else (255, 0, 0)
        d.line([tuple(2 * q) for q in p], fill=c, width=2)
        for q in p: d.ellipse([2 * q[0] - 3, 2 * q[1] - 3, 2 * q[0] + 3, 2 * q[1] + 3], fill=c)
        d.ellipse([2 * p[0][0] - 6, 2 * p[0][1] - 6, 2 * p[0][0] + 6, 2 * p[0][1] + 6], outline=(255, 0, 255), width=2)
    d.text((10, 10), f"{r['uid']} F1 {f:.2f} gt {len(G)} pred {len(P)} tp {m['tp']}", fill=(255, 255, 255))
    im.save(out / f"{f:.2f}_{r['uid']}.jpg", quality=85)
print("mean crop F1", np.mean([s[0] for s in sc]))
