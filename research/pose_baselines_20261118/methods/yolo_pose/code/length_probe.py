#!/usr/bin/env python3
"""Length-aware threshold probe: are low-scoring candidates more often true arms when they are short
(short arms get small boxes, so YOLO's IoU-based score targets are lower)?
    python length_probe.py --pkl runs/e001/rawviews_best_640_0.7_0.01.pkl
Rule: keep if s >= conf * min(1, (L / L0) ** alpha)  (L = predicted arm length in crop px).
"""
import argparse, itertools, json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from postproc import VIEWS, fuse_views
from fasteval import FastEval
ap = argparse.ArgumentParser(); ap.add_argument("--pkl", required=True); ap.add_argument("--tta", type=int, default=4)
ap.add_argument("--merge", type=float, default=4.0)
a = ap.parse_args()
pv = pickle.loads(Path(a.pkl).read_bytes())
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
FE = FastEval(rows); idx = {v: i for i, v in enumerate(VIEWS[8])}
fused = [fuse_views([pv[c][idx[v]] for v in VIEWS[a.tta]], a.merge, 0.01)[:2] for c in range(len(rows))]
P = FE.prep(fused, 0.01)
Ls = [np.array([np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)) for p in x[3]]) for x in P]
# which candidates are a GT arm's nearest candidate within 8 px and that GT is not matched by any candidate scoring >= 0.1
tab = {}
for (s, CG, *_), L in zip(P, Ls):
    for i in range(len(s)):
        near = CG.shape[1] and CG[i].min() <= 8
        sb = 0 if s[i] < 0.05 else 1 if s[i] < 0.1 else 2
        lb = 0 if L[i] < 40 else 1 if L[i] < 80 else 2 if L[i] < 120 else 3
        tab.setdefault((sb, lb), [0, 0])[0 if near else 1] += 1
for k in sorted(tab):
    n, o = tab[k]; print("score band", k[0], "len bin", k[1], f"near-GT {n} other {o} frac {n/(n+o):.2f}")


def evaluate(conf_of, dedup):
    tot = np.zeros(3); groups = {}
    for (s, CG, CC, _, TT), L, gid, g in zip(P, Ls, FE.groups, FE.gts):
        thr = conf_of(L); keep = []
        for i in range(len(s)):
            if s[i] < thr[i]:
                continue
            if len(keep) >= 60:
                break
            if dedup > 0 and any(CC[i, j] < dedup for j in keep):
                continue
            keep.append(i)
        sub = CG[keep]
        pairs = sorted((sub[x, y], x, y) for x in range(sub.shape[0]) for y in range(sub.shape[1]) if sub[x, y] <= 8.0)
        ua, ub, tp = set(), set(), 0
        for _, x, y in pairs:
            if x in ua or y in ub:
                continue
            ua.add(x); ub.add(y); tp += 1
        v = np.array([tp, len(keep) - tp, len(g) - tp], float); tot += v
        groups.setdefault(gid, np.zeros(3)); groups[gid] += v
    pr = lambda t: (t[0] / max(t[0] + t[1], 1), t[0] / max(t[0] + t[2], 1))
    p, r = pr(tot); f = 2 * p * r / max(p + r, 1e-9)
    gf = np.mean([(lambda pp, rr: 2 * pp * rr / max(pp + rr, 1e-9))(*pr(x)) for x in groups.values()])
    return dict(precision=round(p, 4), recall=round(r, 4), f1=round(f, 4), group_macro_f1=round(float(gf), 4))


res = []
for c, L0, al, dd in itertools.product((0.08, 0.1, 0.12, 0.15), (40, 60, 80, 120), (0.0, 0.5, 1.0, 1.5), (7, 8)):
    res.append(dict(conf=c, L0=L0, alpha=al, dedup=dd, **evaluate(lambda L: c * np.minimum(1, (np.maximum(L, 1) / L0) ** al), dd)))
print("baseline (alpha 0)", max([x for x in res if x["alpha"] == 0], key=lambda x: x["f1"]))
res.sort(key=lambda x: -x["f1"])
for x in res[:6]:
    print(x)
