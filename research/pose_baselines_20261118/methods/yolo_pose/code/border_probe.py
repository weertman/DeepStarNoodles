#!/usr/bin/env python3
"""Where does the grey border help? Single view (view 0) of two raw-view caches (e.g. pad 0 vs pad 128), each at its
own conf: recall by distance of the GT tip to the crop edge and by GT length; false positives by the same split.
    python border_probe.py --exp e012 --a rawviews_best_640_0.7_0.01.pkl:0.45 --b rawviews_best_640_0.7_0.01_pad128.pkl:0.35"""
import argparse, json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from postproc import postprocess  # noqa: E402
from fasteval import _res2, _ch  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True); ap.add_argument("--a"); ap.add_argument("--b")
ap.add_argument("--dedup", type=float, default=7.0)
a = ap.parse_args()
run = Path("/workspace/pb/methods/yolo_pose/runs") / a.exp
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]


def edge(p):
    p = np.asarray(p, float); return float(np.min(np.r_[p.ravel(), 512 - p.ravel()]))


def tipedge(p):
    q = np.asarray(p, float)[-1]; return float(min(q[0], q[1], 512 - q[0], 512 - q[1]))


EB = [-1e9, 4, 16, 48, 1e9]; LB = [0, 40, 80, 120, 1e9]
for spec in (a.a, a.b):
    f, conf = spec.split(":"); pv = pickle.loads((run / f).read_bytes())
    hitE = np.zeros(4); totE = np.zeros(4); hitL = np.zeros(4); totL = np.zeros(4); fpE = np.zeros(4); npE = np.zeros(4)
    for r, p in zip(rows, pv):
        sc, xy = p[0][:2]
        pr = postprocess(sc, xy, None, conf=float(conf), dedup_px=a.dedup, max_det=60)
        P = [_res2(q) for q in pr]; G = [np.asarray(g, np.float32) for g in r["arms_gt"]]
        pairs = sorted((_ch(x, g), i, j) for i, x in enumerate(P) for j, g in enumerate(G))
        ui, uj = set(), set()
        for d, i, j in pairs:
            if d > 8: break
            if i in ui or j in uj: continue
            ui.add(i); uj.add(j)
        for j, g in enumerate(G):
            e = np.searchsorted(EB, tipedge(g)) - 1; L = np.linalg.norm(np.diff(g, axis=0), axis=1).sum()
            l = np.searchsorted(LB, L) - 1
            totE[e] += 1; hitE[e] += j in uj; totL[l] += 1; hitL[l] += j in uj
        for i, q in enumerate(pr):
            e = np.searchsorted(EB, tipedge(q)) - 1; npE[e] += 1; fpE[e] += i not in ui
    print(f, "conf", conf)
    print("  recall by GT tip-to-edge <4/4-16/16-48/>48 px:", " ".join(f"{h/t:.3f}({int(t)})" for h, t in zip(hitE, totE)))
    print("  FP by pred tip-to-edge (fp/n):            ", " ".join(f"{int(x)}/{int(n)}" for x, n in zip(fpE, npE)))
    print("  recall by GT length <40/40-80/80-120/>120:", " ".join(f"{h/t:.3f}({int(t)})" for h, t in zip(hitL, totL)))
