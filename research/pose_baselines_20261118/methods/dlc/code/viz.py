"""Draw GT arms (green), predicted arms (red) and raw assembled keypoints (yellow) for a few val crops."""
import json, pickle, sys, numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, "/workspace/pb/methods/dlc/code")
from predictor import poses_to_arms
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
raw = pickle.load(open(sys.argv[1], "rb")); pp = json.loads(open(sys.argv[2]).read()); out = sys.argv[3]
idx = [int(i) for i in sys.argv[4].split(",")]
tiles = []
for i in idx:
    r, q = rows[i], raw[i]
    im = Image.open("/workspace/pb/data/" + r["image"]).convert("RGB"); d = ImageDraw.Draw(im)
    for g in r["arms_gt"]:
        d.line([tuple(p) for p in g], fill=(0, 255, 0), width=2)
    for a, _ in poses_to_arms(q, **pp):
        d.line([tuple(p) for p in a], fill=(255, 0, 0), width=2)
    for ind in q:
        for k, (x, y, s) in enumerate(ind[:, :3]):
            if s >= pp["pthr"]:
                d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(255, 255, 0) if k else (0, 200, 255))
    d.text((5, 5), f"{i} gt {len(r['arms_gt'])}", fill=(255, 255, 255))
    tiles.append(im)
W = Image.new("RGB", (512 * len(tiles), 512))
for j, t in enumerate(tiles):
    W.paste(t, (512 * j, 0))
W.save(out)
