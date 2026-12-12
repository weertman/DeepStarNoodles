#!/usr/bin/env python3
"""Run the BUCTD predictor on val and save, per crop, the conditions (DEKR arms) and the CTD re-predictions.

    python ctd_dump.py --cfg cfg.json --out runs/<exp>
writes <out>/both.pkl = list of (cond (N, K, 3), ctd (N, K, 3)) in val.jsonl order; row i of ctd is the CTD
pose for condition i. ctd_fuse.py grid-searches CTD-only and CTD/DEKR fusion rules on it (locally).
"""
import argparse, json, pickle, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = Path("/workspace/pb")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cfg", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.loads(Path(a.cfg).read_text())
    from ctd_predictor import Predictor, conditions
    pred = Predictor("cuda", **cfg)
    rows = [json.loads(l) for l in open(ROOT / "data/val.jsonl")]
    out = []
    t = time.time()
    for i in range(0, len(rows), 16):
        imgs = [np.asarray(Image.open(ROOT / "data" / r["image"]).convert("RGB")) for r in rows[i:i + 16]]
        bu = pred.bu.raw(imgs)
        conds = [conditions(q, **pred.cond) for q in bu]
        todo = [(j, im, c) for j, (im, c) in enumerate(zip(imgs, conds)) if len(c)]
        ctd = [np.zeros((0, bu[0].shape[1], 3)) for _ in imgs]
        if todo:
            res = pred.ctd.inference([(np.ascontiguousarray(im), {"cond_kpts": c}) for _, im, c in todo])
            for (j, _, c), r in zip(todo, res):
                ctd[j] = np.asarray(r["bodyparts"])[..., :3][: len(c)]
                assert len(ctd[j]) == len(c), (len(ctd[j]), len(c))
        out += list(zip(conds, ctd))
    print("crops", len(out), "s", round(time.time() - t, 1), "arms", sum(len(c) for c, _ in out))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    pickle.dump(out, open(Path(a.out) / "both.pkl", "wb"))


if __name__ == "__main__":
    main()
