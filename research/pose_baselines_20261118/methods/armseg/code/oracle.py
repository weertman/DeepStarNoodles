#!/usr/bin/env python3
"""Upper bound of the encoding: rasterize the val label polygons, extract centrelines, score.
oracle.py datasets/<name> out.json [cfg-json]"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
import predictor as P
PB = Path("/workspace/pb"); D = Path(sys.argv[1]); CFG = {**P.DEFAULTS, **(json.loads(sys.argv[3]) if len(sys.argv) > 3 else {})}

def one(uid):
    polys = []
    for line in (D / "labels/val" / f"{uid}.txt").read_text().splitlines():
        v = np.array(line.split()[1:], float).reshape(-1, 2) * 512
        m = np.zeros((512, 512), np.uint8); cv2.fillPoly(m, [np.round(v).astype(np.int32)], 1)
        p = P.centreline(m.astype(bool), CFG)
        if p is not None:
            polys.append(np.round(p, 2).tolist())
    return polys

rows = [json.loads(l) for l in open(PB / "data/val.jsonl")]
with Pool(16) as pool:
    out = pool.map(one, [r["uid"] for r in rows])
Path(sys.argv[2]).write_text(json.dumps({r["uid"]: o for r, o in zip(rows, out)}))
