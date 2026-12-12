#!/usr/bin/env python3
"""Offline sweep of multi-view averaging (CPU only) on a views dump (dump.py with "views"), optionally followed by
the node-wise merge with a second pipeline's dump and the fill rule (merge_local.py).
Per n4 instance (group of M candidates, original first): candidates of the chosen views whose symmetric Chamfer to
the original is < T are averaged node by node with weights w_view * peak ** g. Score = centroid x mean CI peak of
the original (score_mode prod).
    python avg_local.py VIEWS.pkl M B.pkl out.jsonl [workers] [grid]"""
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
RV = pickle.load(open(sys.argv[1], "rb")); M = int(sys.argv[2])
RB = pickle.load(open(sys.argv[3], "rb")) if sys.argv[3] != "-" else None


def views_insts(r, c):
    kps, cen, pk, grp = r
    grp = np.asarray(grp) if grp is not None else np.arange(len(kps))
    pk = np.nan_to_num(pk, nan=0.0); view = grp % M; gid = grp // M
    out = []
    for g in np.unique(gid):
        idx = np.where(gid == g)[0]; r0 = idx[0]
        if view[r0] != 0:
            continue
        kr = kps[r0].astype(float); okr = np.isfinite(kr).all(1)
        if okr.sum() < 3:
            continue
        s = float(np.nan_to_num(cen[r0])) * float(pk[r0].mean())
        if s < c["msa"]:
            continue
        dr = _resample(kr[okr])
        num = np.zeros(kr.shape); den = np.zeros(len(kr))
        for j in idx:
            if view[j] not in c["use"]:
                continue
            kj = kps[j].astype(float); ok = np.isfinite(kj).all(1)
            if j != r0 and (ok.sum() < 2 or _sym_chamfer(_resample(kj[ok]), dr) >= c["T"]):
                continue
            w = c["w"][view[j]] * (pk[j] ** c["g"] + 1e-6) * ok
            num += w[:, None] * np.nan_to_num(kj); den += w
        k = np.where(okr[:, None], num / np.maximum(den, 1e-12)[:, None], np.nan)
        out.append((s, k, pk[r0], _resample(k[okr])))
    return dedup(out)


def dedup(out, d=6.0):
    out.sort(key=lambda a: -a[0]); keep = []
    for a in out:
        if all(_sym_chamfer(a[3], b[3]) > d for b in keep):
            keep.append(a)
    return keep


def plain_insts(r, ms):
    kps, cen, pk, _ = r; out = []
    for k, cc, p in zip(kps, cen, pk):
        ok = np.isfinite(k).all(1)
        if ok.sum() < 3:
            continue
        s = float(np.nan_to_num(cc)) * float(np.nan_to_num(p, nan=0.0).mean())
        if s >= ms:
            out.append((s, k.astype(float), np.nan_to_num(p, nan=0.0), _resample(k[ok].astype(float))))
    return dedup(out)


def merge(a, b, g, wb):
    ka, kb, pa, pb = a[1], b[1], a[2], b[2]
    both = np.isfinite(ka).all(1) & np.isfinite(kb).all(1); k = ka.copy()
    wa_, wb_ = (pa ** g)[both] + 1e-6, wb * (pb ** g)[both] + 1e-6
    k[both] = (wa_[:, None] * ka[both] + wb_[:, None] * kb[both]) / (wa_ + wb_)[:, None]
    return k[np.isfinite(k).all(1)]


def run(c):
    tot = np.zeros(3); groups = defaultdict(lambda: np.zeros(3)); nm = na = 0
    for i, r in enumerate(rows):
        A = views_insts(RV[i], c)
        mate = {}
        if RB is not None and c["mT"] > 0:
            Bm = plain_insts(RB[i], 0.0)
            pairs = sorted((_sym_chamfer(a[3], b[3]), x, y) for x, a in enumerate(A) for y, b in enumerate(Bm))
            ua, ub = set(), set()
            for d, x, y in pairs:
                if d >= c["mT"]:
                    break
                if x in ua or y in ub:
                    continue
                ua.add(x); ub.add(y); mate[x] = Bm[y]
        arms = [merge(a, mate[x], c["mg"], c["mwb"]) if x in mate else a[1][np.isfinite(a[1]).all(1)] for x, a in enumerate(A)]
        nm += len(mate)
        if RB is not None and c["sep"] > 0:
            dense = [_resample(p) for p in arms]
            for b in plain_insts(RB[i], c["msb"]):
                if all(_sym_chamfer(b[3], q) > c["sep"] for q in dense):
                    arms.append(b[1][np.isfinite(b[1]).all(1)]); dense.append(b[3]); na += 1
        m = match_arms([np.asarray(p, np.float32) for p in arms], [np.asarray(gg, np.float32) for gg in r["arms_gt"]], 8.0)
        v = np.array([m["tp"], m["fp"], m["fn"]], float); tot += v; groups[r["split_group_id"]] += v
    f = lambda x: 2 * x[0] / (2 * x[0] + x[1] + x[2]) if x[0] else 0.0
    return {**c, "use": list(c["use"]), "merged": nm, "added": na, "precision": round(tot[0] / (tot[0] + tot[1]), 4),
            "recall": round(tot[0] / (tot[0] + tot[2]), 4), "f1": round(f(tot), 4),
            "group_macro_f1": round(float(np.mean([f(gg) for gg in groups.values()])), 4)}


if __name__ == "__main__":
    which = sys.argv[6] if len(sys.argv) > 6 else "coarse"
    base = dict(msa=0.07, T=8.0, g=1.0, w=[1.0] * M, use=[0], mT=0, mg=2, mwb=0.5, msb=0.125, sep=0)
    grid = []
    if which == "coarse":  # views only (no second pipeline): which views help, how strict
        for use in [[0], [0, 1], [0, 1, 2, 3], [0, 4], [0, 4, 5, 6], [0, 1, 4], list(range(M))]:
            for T, g in itertools.product([6, 8, 12], [0, 1, 2]):
                grid.append({**base, "use": use, "T": T, "g": g})
        for wo in [0.5, 2.0, 3.0]:
            grid.append({**base, "use": list(range(M)), "T": 8, "g": 1, "w": [wo] + [1.0] * (M - 1)})
    elif which == "full":  # views + merge with the n5 pipeline + fill
        for use, T, g in [([0], 8, 1), ([0, 1], 8, 1), (list(range(M)), 8, 1), (list(range(M)), 12, 1), ([0, 1, 2, 3], 8, 1), ([0, 4, 5, 6], 8, 1)]:
            for mT, mwb in itertools.product([0, 8, 12], [0.25, 0.5, 1.0]):
                grid.append({**base, "use": use, "T": T, "g": g, "mT": mT, "mwb": mwb, "sep": 8.0})
    else:
        grid = [json.loads(l) for l in open(which)]
    with Pool(int(sys.argv[5]) if len(sys.argv) > 5 else 12) as pool, open(sys.argv[4], "w") as fo:
        for res in pool.imap_unordered(run, grid):
            fo.write(json.dumps(res) + "\n"); fo.flush()
