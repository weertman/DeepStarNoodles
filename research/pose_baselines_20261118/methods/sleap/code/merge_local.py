#!/usr/bin/env python3
"""Offline n4/n5 union with node-wise averaging of arms both pipelines found (CPU only).
Hypothesis: the two top-down pipelines see each arm from different anchors/crops, so their node errors are partly
independent; averaging matched arms node by node should turn some 8-16 px near-misses into matches.
A arms (prod score >= msa, dedup 6) are kept; each is paired (closest first, one to one) with a B instance
(prod >= msb_match) whose symmetric Chamfer is < T; paired nodes are averaged with weights peak^g (B weight * wb);
nodes missing in A are taken from B when fill_nodes. Then unpaired B arms (prod >= msb_fill, dedup 6) farther than
sep from every kept arm are added (the round-6 "fill" rule).
    python merge_local.py A.pkl B.pkl out.jsonl [workers] [grid]"""
import itertools, json, pickle, sys
from multiprocessing import Pool
from pathlib import Path
from collections import defaultdict
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
BASE = HERE.parents[2] if (HERE.parents[2] / "core_snapshot").exists() else Path("/workspace/pb")
sys.path.insert(0, str(BASE / "core_snapshot"))
from predictor import _resample, _sym_chamfer
from deepstarnoodles.evaluate_decode import match_arms
rows = [json.loads(l) for l in open(BASE / "data" / "val.jsonl")]
RA = pickle.load(open(sys.argv[1], "rb")); RB = pickle.load(open(sys.argv[2], "rb"))


def insts(r, ms, dedup=6.0):
    """-> list of (score, kps K x 2 with nan, peaks K, dense polyline) after min_nodes 3, min score, dedup."""
    kps, cen, pk, _ = r
    out = []
    for k, c, p in zip(kps, cen, pk):
        ok = np.isfinite(k).all(1)
        if ok.sum() < 3:
            continue
        s = float(np.nan_to_num(c)) * float(np.nan_to_num(p, nan=0.0).mean())
        if s < ms:
            continue
        out.append((s, k.astype(float), np.nan_to_num(p, nan=0.0).astype(float), _resample(k[ok].astype(float))))
    out.sort(key=lambda a: -a[0])
    keep = []
    for a in out:
        if dedup <= 0 or all(_sym_chamfer(a[3], b[3]) > dedup for b in keep):
            keep.append(a)
    return keep


def merge(a, b, g, wb, fill_nodes):
    ka, kb, pa, pb = a[1], b[1], a[2], b[2]
    fa, fb = np.isfinite(ka).all(1), np.isfinite(kb).all(1)
    k = ka.copy()
    both = fa & fb
    wa_, wb_ = (pa ** g)[both] + 1e-6, wb * (pb ** g)[both] + 1e-6
    k[both] = (wa_[:, None] * ka[both] + wb_[:, None] * kb[both]) / (wa_ + wb_)[:, None]
    if fill_nodes:
        m = ~fa & fb; k[m] = kb[m]
    ok = np.isfinite(k).all(1)
    return k[ok]


def run(c):
    tot = np.zeros(3); groups = defaultdict(lambda: np.zeros(3)); nmerged = nadded = 0
    for r, ra, rb in zip(rows, RA, RB):
        A = insts(ra, c["msa"]); Bm = insts(rb, c["msb_match"])
        pairs = sorted((_sym_chamfer(a[3], b[3]), i, j) for i, a in enumerate(A) for j, b in enumerate(Bm)) if c["T"] > 0 else []
        ua, ub, mate = set(), set(), {}
        for d, i, j in pairs:
            if d >= c["T"]:
                break
            if i in ua or j in ub:
                continue
            ua.add(i); ub.add(j); mate[i] = j
        arms = []
        for i, a in enumerate(A):
            if i in mate:
                arms.append(merge(a, Bm[mate[i]], c["g"], c["wb"], c["fill_nodes"])); nmerged += 1
            else:
                arms.append(a[1][np.isfinite(a[1]).all(1)])
        dense = [_resample(p) for p in arms]
        for b in insts(rb, c["msb_fill"]):
            if all(_sym_chamfer(b[3], q) > c["sep"] for q in dense):
                arms.append(b[1][np.isfinite(b[1]).all(1)]); dense.append(b[3]); nadded += 1
        m = match_arms([np.asarray(p, np.float32) for p in arms], [np.asarray(gg, np.float32) for gg in r["arms_gt"]], 8.0)
        v = np.array([m["tp"], m["fp"], m["fn"]], float); tot += v; groups[r["split_group_id"]] += v
    f = lambda x: 2 * x[0] / (2 * x[0] + x[1] + x[2]) if x[0] else 0.0
    return {**c, "merged": nmerged, "added": nadded, "precision": round(tot[0] / (tot[0] + tot[1]), 4),
            "recall": round(tot[0] / (tot[0] + tot[2]), 4), "f1": round(f(tot), 4),
            "group_macro_f1": round(float(np.mean([f(gg) for gg in groups.values()])), 4)}


if __name__ == "__main__":
    which = sys.argv[5] if len(sys.argv) > 5 else "coarse"
    grid = [dict(msa=0.07, msb_match=0.125, msb_fill=0.125, sep=8.0, T=0, g=1, wb=1.0, fill_nodes=False)]  # = round-6 best
    if which == "coarse":
        for T, g, wb, fn, mbm in itertools.product([6, 8, 12, 16], [0, 1, 2], [0.5, 1.0], [False, True], [0.0, 0.125]):
            grid.append(dict(msa=0.07, msb_match=mbm, msb_fill=0.125, sep=8.0, T=T, g=g, wb=wb, fill_nodes=fn))
    else:
        grid = [json.loads(l) for l in open(which)]
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 12) as pool, open(sys.argv[3], "w") as fo:
        for res in pool.imap_unordered(run, grid):
            fo.write(json.dumps(res) + "\n"); fo.flush()
