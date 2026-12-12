#!/usr/bin/env python3
"""Geometric rescoring probe: do true arms that score low have their base near the disc centre, and do false
positives (neighbour stars, stray traces) have their base far from it?
    python center_probe.py --pkl runs/e001/rawviews_best_640_0.7_0.01.pkl --tta 4 --merge 4
Centre = score-weighted median of the base keypoints of confident fused candidates (score >= anchor).
Rescore: s' = s * exp(-(max(0, d/L - r0))^2 / w^2) + bonus * s * [d/L < r0]  (d = base-centre distance,
L = median length of the confident arms). Grid over (anchor, r0, w, bonus) x conf x dedup on the fast evaluator.
"""
import argparse, itertools, json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from postproc import VIEWS, fuse_views
from fasteval import FastEval
ap = argparse.ArgumentParser(); ap.add_argument("--pkl", required=True); ap.add_argument("--tta", type=int, default=4)
ap.add_argument("--merge", type=float, default=4.0); ap.add_argument("--out")
a = ap.parse_args()
pv = pickle.loads(Path(a.pkl).read_bytes())
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
FE = FastEval(rows); idx = {v: i for i, v in enumerate(VIEWS[8])}
fused = [fuse_views([pv[c][idx[v]] for v in VIEWS[a.tta]], a.merge, 0.01)[:2] for c in range(len(rows))]
P = FE.prep(fused, 0.01)
print("prepped", flush=True)


def feats(s, Pk, anchor):
    """normalised base-centre distance per candidate (in prep order)."""
    if len(s) == 0:
        return np.zeros(0)
    base = np.array([p[0] for p in Pk]); tip = np.array([p[-1] for p in Pk])
    L = np.array([np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)) for p in Pk])
    m = s >= anchor
    if m.sum() < 3:
        m = np.zeros(len(s), bool); m[:min(3, len(s))] = True
    w = s[m]
    c = np.array([np.median(np.repeat(base[m][:, 0], np.ceil(w * 10).astype(int))),
                  np.median(np.repeat(base[m][:, 1], np.ceil(w * 10).astype(int)))])
    Lm = max(np.median(L[m]), 10.0)
    return np.linalg.norm(base - c, axis=1) / Lm


def evaluate(s2_all, conf, dedup):
    tot = np.zeros(3); groups = {}
    for (s, CG, CC, _, TT), s2, gid, g in zip(P, s2_all, FE.groups, FE.gts):
        o = np.argsort(-s2, kind="stable"); keep = []
        for i in o:
            if s2[i] < conf or len(keep) >= 60:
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


# diagnostics: d/L of candidates that are the closest-match TP vs others, by score band
D = {an: [feats(x[0], x[3], an) for x in P] for an in (0.3, 0.5)}
d = D[0.3]
good, bad = [], []
for (s, CG, *_), dd in zip(P, d):
    for i in range(len(s)):
        (good if (CG.shape[1] and CG[i].min() <= 8) else bad).append((s[i], dd[i]))
good, bad = np.array(good), np.array(bad)
for lo, hi in [(0.01, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 1.01)]:
    gq = good[(good[:, 0] >= lo) & (good[:, 0] < hi), 1]; bq = bad[(bad[:, 0] >= lo) & (bad[:, 0] < hi), 1]
    print(f"score [{lo},{hi}): near-GT n={len(gq)} d/L q25/50/75={np.percentile(gq,[25,50,75]).round(2) if len(gq) else '-'}  "
          f"other n={len(bq)} d/L q25/50/75={np.percentile(bq,[25,50,75]).round(2) if len(bq) else '-'}", flush=True)
base = [x[0] for x in P]
print("baseline", max((dict(conf=c, dedup=dd, **evaluate(base, c, dd)) for c in (0.08, 0.1, 0.12) for dd in (7, 8, 9)), key=lambda x: x["f1"]), flush=True)
res = []
for an, r0, w, bonus in itertools.product((0.3, 0.5), (0.3, 0.5, 0.8), (0.3, 0.6, 1.0), (0.0, 0.5, 1.0)):
    s2 = [s * np.exp(-np.maximum(0, dd / 1 - r0) ** 2 / w ** 2) * (1 + bonus * (dd < r0)) for s, dd in zip(base, D[an])]
    for c, dd in itertools.product((0.06, 0.08, 0.1, 0.12, 0.15, 0.2), (7, 8, 9)):
        res.append(dict(anchor=an, r0=r0, w=w, bonus=bonus, conf=c, dedup=dd, **evaluate(s2, c, dd)))
res.sort(key=lambda x: -x["f1"])
for x in res[:8]:
    print(x)
if a.out:
    Path(a.out).write_text(json.dumps(res))
