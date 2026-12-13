#!/usr/bin/env python3
"""Dump raw top-down instances (kps, scores, peaks, groups) for all val crops, with progress.
    python dump.py <cfg.json> <out.pkl>"""
import json, pickle, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
import predictor as P
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
pr = P.Predictor("cuda", **json.load(open(sys.argv[1])))
pr._postprocess = lambda *a: a
raw = []; t0 = time.time()
for i in range(0, len(rows), 8):
    imgs = [np.asarray(Image.open("/workspace/pb/data/" + r["image"]).convert("RGB")) for r in rows[i:i + 8]]
    raw += pr._predict_scored(imgs)
    print(i + len(imgs), round(time.time() - t0), flush=True)
pickle.dump(raw, open(sys.argv[2], "wb"))
print("done", round(time.time() - t0))
