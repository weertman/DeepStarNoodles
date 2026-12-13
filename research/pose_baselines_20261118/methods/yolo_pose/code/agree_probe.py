#!/usr/bin/env python3
"""Rescoring probe on fused TTA clusters (fast evaluator, val).

Hypothesis: after fusing the dihedral views, a real arm is found by most views with consistent geometry, while a
false positive is supported by fewer views and its members disagree. fuse_views scores a cluster by sum/n_views,
which already mixes support and score; this probe adds one-parameter penalties on the members' geometric spread
(mean Chamfer of members to the fused polyline, in px) and on the support fraction, and checks whether either
re-ranks candidates better than the plain fused score.

    python agree_probe.py --pkl runs/e011/rawviews_best_640_0.7_0.01_pad64.pkl --tta 8 --merge 6
"""
import argparse, itertools, json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from postproc import VIEWS, _fixed
from fasteval import FastEval

ap = argparse.ArgumentParser(); ap.add_argument("--pkl", required=True); ap.add_argument("--tta", type=int, default=8)
ap.add_argument("--merge", type=float, default=6.0)
a = ap.parse_args()
pv = pickle.loads(Path(a.pkl).read_bytes())
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
FE = FastEval(rows)
idx = {v: i for i, v in enumerate(VIEWS[len(pv[0])])}


def fuse_feat(per_view, merge_px, min_raw=0.01):
    """Same clustering as postproc.fuse_views (kp=mean); also returns per-cluster support and spread."""
    nv = len(per_view)
    items = [(float(s), kp, vi) for vi, (sc, xy) in enumerate(per_view) for s, kp in zip(sc, xy) if s >= min_raw]
    items.sort(key=lambda x: -x[0])
    reps, mem = [], []
    for s, kp, vi in items:
        d = _fixed(kp)
        j = -1
        if reps:
            R = np.stack(reps)
            D = np.linalg.norm(R[:, :, None] - d[None, None], axis=3)
            ch = 0.5 * (D.min(2).mean(1) + D.min(1).mean(1))
            for c in np.argsort(ch):
                if ch[c] >= merge_px:
                    break
                if vi not in mem[c][2]:
                    j = int(c); break
            if j < 0 and ch.min() < merge_px:
                continue
        if j < 0:
            reps.append(d); mem.append([[s], [kp], {vi}])
        else:
            mem[j][0].append(s); mem[j][1].append(kp); mem[j][2].add(vi)
    sc, kps, sup, spr, smax = [], [], [], [], []
    for m in mem:
        w = np.asarray(m[0]); K = np.stack(m[1])
        f = np.average(K, axis=0, weights=w)
        fd = _fixed(f)
        dd = []
        for k in K:
            D = np.linalg.norm(_fixed(k)[:, None] - fd[None], axis=2)
            dd.append(0.5 * (D.min(1).mean() + D.min(0).mean()))
        sc.append(w.sum() / nv); kps.append(f); sup.append(len(w) / nv)
        spr.append(float(np.average(dd, weights=w))); smax.append(w.max())
    return [np.array(x) for x in (sc, sup, spr, smax)], (np.stack(kps) if kps else np.zeros((0, 1, 2)))


feats = [fuse_feat([p[idx[v]] for v in VIEWS[a.tta]], a.merge) for p in pv]
confs = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]


def run(name, fn):
    cands = [(fn(*f), k) for f, k in feats]
    P = FE.prep(cands, 0.05)
    best = max((dict(conf=c, dedup=dd, **FE.evaluate(P, c, dd)) for c in confs for dd in (6, 7, 8)), key=lambda x: x["f1"])
    print(name, {k: round(float(v), 4) for k, v in best.items()}, flush=True)


run("base sum/nv", lambda s, sup, spr, smax: s)
for tau in (2, 3, 4, 6):
    run(f"spread exp(-spr/{tau})", lambda s, sup, spr, smax, tau=tau: s * np.exp(-spr / tau))
for g in (0.5, 1.0, 2.0):
    run(f"support^{g}", lambda s, sup, spr, smax, g=g: s * sup ** g)
for g in (0.5, 1.0):
    run(f"mean member score * sup^{g}", lambda s, sup, spr, smax, g=g: (s / np.maximum(sup, 1e-6)) * sup ** g)

# diagnostics: spread of near-GT vs other candidates in score bands
gts = FE.gts
from fasteval import _res2, _ch  # noqa: E402
near, far = [], []
for ((s, sup, spr, smax), k), g in zip(feats, gts):
    for i in range(len(s)):
        if s[i] < 0.1 or s[i] > 0.6:
            continue
        d = _res2(k[i]); c = min([_ch(d, gg) for gg in g] or [99])
        (near if c <= 8 else far).append((s[i], sup[i], spr[i]))
near, far = np.array(near), np.array(far)
print("score 0.1-0.6: near-GT n", len(near), "median sup/spread", np.median(near[:, 1]).round(3), np.median(near[:, 2]).round(2),
      "| others n", len(far), np.median(far[:, 1]).round(3), np.median(far[:, 2]).round(2))
