#!/usr/bin/env python3
"""Sweep DLC assembly / peak-finding settings for one snapshot on val (small post-proc grid each).

    python sweep_assembly.py --cfg base_cfg.json --out runs/<exp>/asm --sweep sweep.json
sweep.json: list of {"predictor": {...}, "assembler": {...}} overrides merged into base cfg.
"""
import argparse, itertools, json, pickle, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402
from predictor import Predictor  # noqa: E402

PB = Path("/workspace/pb")
PP = [dict(pthr=pt, min_kpts=mk, smooth=2, extend_base=True, ring_px=8.0)
      for pt, mk in itertools.product([0.15, 0.25, 0.35, 0.5], [3, 4, 5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--sweep", required=True)
    a = ap.parse_args()
    base = json.loads(Path(a.cfg).read_text()); sweep = json.loads(Path(a.sweep).read_text())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(PB / "data" / "val.jsonl")]
    for r in rows:
        r["_gt"] = [np.asarray(g, np.float32) for g in r["arms_gt"]]
    imgs = [np.asarray(Image.open(PB / "data" / r["image"]).convert("RGB")) for r in rows]
    summary = []
    for i, ov in enumerate(sweep):
        cfg = dict(base)
        cfg["predictor"] = {**base.get("predictor", {}), **ov.get("predictor", {})}
        cfg["assembler"] = {**base.get("assembler", {}), **ov.get("assembler", {})}
        pred = Predictor("cuda", **cfg)
        t = time.time(); raw = []
        for j in range(0, len(imgs), 16):
            raw += pred.raw(imgs[j:j + 16])
        t_inf = time.time() - t
        pickle.dump(raw, open(out / f"raw_{i}.pkl", "wb"))
        ev._G = (rows, raw)
        with Pool(len(PP)) as pool:
            res = pool.map(ev._grid_one, PP)
        f, p, r, d = max(res, key=lambda x: x[0])
        line = dict(i=i, override=ov, f1=round(f, 4), p=round(p, 4), r=round(r, 4), pp=d, crops_per_s=round(len(imgs) / t_inf, 1))
        summary.append(line); print(json.dumps(line), flush=True)
        del pred
    (out / "sweep_results.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
