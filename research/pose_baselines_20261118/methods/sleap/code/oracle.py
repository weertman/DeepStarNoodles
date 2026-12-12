#!/usr/bin/env python3
"""Diagnostics on val.
  python oracle.py repr --k 8 --out x.json          GT arms resampled to K nodes (representation ceiling)
  python oracle.py gtcen --ci <ci_model_dir> --k 8 --out x.json [--thr 0.1]   CI model with ground-truth centroids
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert import resample
ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--k", type=int, default=8)
ap.add_argument("--ci"); ap.add_argument("--out", required=True); ap.add_argument("--thr", type=float, default=0.1)
ap.add_argument("--jitter", type=float, default=0.0); ap.add_argument("--along", type=int, default=0)
a = ap.parse_args()
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
if a.mode == "repr":
    out = {r["uid"]: [resample(arm, a.k).tolist() for arm in r["arms_raw"]] for r in rows}
else:
    import sleap_io as sio
    from sleap_nn.inference.predictor import Predictor as SP
    from loguru import logger; logger.disable("sleap_nn")
    sp = SP.from_model_paths([a.ci], device="cuda", batch_size=2, peak_threshold=a.thr)
    lab = sio.load_slp(f"/workspace/pb/methods/sleap/data/val_k{a.k}.slp")
    if a.jitter > 0:  # shift every GT instance (hence its anchor) by `jitter` px: random direction, or along the arm
        rng = np.random.default_rng(0)
        for lf in lab.labeled_frames:
            new = []
            for inst in lf.instances:
                p = inst.numpy().astype(float)
                if a.along:
                    v = p[min(len(p) - 1, a.k // 2 + 1)] - p[a.k // 2 - 1]; v = v / (np.linalg.norm(v) + 1e-9) * rng.choice([-1, 1])
                else:
                    th = rng.uniform(0, 2 * np.pi); v = np.array([np.cos(th), np.sin(th)])
                new.append(sio.Instance.from_numpy(p + a.jitter * v, skeleton=inst.skeleton))
            lf.instances = new
    pl = sp.predict(lab, make_labels=True)
    out = {r["uid"]: [] for r in rows}
    for lf in pl.labeled_frames:
        uid = rows[lf.frame_idx]["uid"]
        for inst in lf.instances:
            p = inst.numpy(); p = p[np.isfinite(p).all(1)]
            if len(p) >= 2: out[uid].append(p.tolist())
json.dump(out, open(a.out, "w"))
