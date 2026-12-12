#!/usr/bin/env python3
"""Offline union of two top-down pipelines from raw dumps (sweep.py --dump), CPU only (no torch needed).
Rule: A's arms (min_score_a, dedup) are kept; a B arm (min_score_b) is added only when its symmetric Chamfer
distance to every kept arm exceeds sep_px (so B fills arms A missed, rather than re-voting on A's).
    python union_local.py A.pkl B.pkl out.jsonl [workers]"""
import itertools, json, pickle, sys, types
from multiprocessing import Pool
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
BASE = HERE.parents[2] if (HERE.parents[2] / "core_snapshot").exists() else Path("/workspace/pb")
sys.path.insert(0, str(BASE / "core_snapshot"))
import predictor as P
from deepstarnoodles.evaluate_decode import match_arms
from collections import defaultdict
rows = [json.loads(l) for l in open(BASE / "data" / "val.jsonl")]
RA = pickle.load(open(sys.argv[1], "rb")); RB = pickle.load(open(sys.argv[2], "rb"))


def mk(ms, mode, dd):
    q = P.Predictor.__new__(P.Predictor)
    q.min_nodes, q.min_score, q.min_length, q.smooth, q.dedup = 3, ms, 0.0, "none", dd
    q.merge_frag, q.as_select, q.score_mode = False, "best", mode
    return q


def run(c):
    qa = mk(c["min_score_a"], c["mode_a"], 6); qb = mk(c["min_score_b"], c["mode_b"], 6)
    tot = np.zeros(3); groups = defaultdict(lambda: np.zeros(3)); added = 0
    for r, ra, rb in zip(rows, RA, RB):
        A = qa._dedup(qa._postprocess(*ra)) if c["use_a"] else []
        dense = [P._resample(np.asarray(p, float)) for p in A]
        for p in (qb._dedup(qb._postprocess(*rb)) if c["sep"] is not None else []):
            rp = P._resample(np.asarray(p, float))
            if all(P._sym_chamfer(rp, q) > c["sep"] for q in dense):
                A.append(p); dense.append(rp); added += 1
        m = match_arms([np.asarray(p, np.float32) for p in A], [np.asarray(g, np.float32) for g in r["arms_gt"]], 8.0)
        v = np.array([m["tp"], m["fp"], m["fn"]], float); tot += v; groups[r["split_group_id"]] += v
    f = lambda x: 2 * x[0] / (2 * x[0] + x[1] + x[2]) if x[0] else 0.0
    return {**c, "added": added, "precision": round(tot[0] / (tot[0] + tot[1]), 4), "recall": round(tot[0] / (tot[0] + tot[2]), 4),
            "f1": round(f(tot), 4), "group_macro_f1": round(float(np.mean([f(g) for g in groups.values()])), 4)}


if __name__ == "__main__":
    grid = []
    if len(sys.argv) > 5 and sys.argv[5] == "fine":
        for ma, msa in [("centroid", 0.15), ("centroid", 0.12), ("centroid", 0.18), ("prod", 0.05), ("prod", 0.07)]:
            for msb, sep in itertools.product([0.05, 0.075, 0.1, 0.125, 0.15], [5, 6, 7, 8, 10]):
                grid.append(dict(use_a=True, mode_a=ma, min_score_a=msa, mode_b="prod", min_score_b=msb, sep=sep))
    for ma, msa in ([] if grid else [("centroid", 0.15), ("prod", 0.05), ("centroid", 0.1)]):
        grid.append(dict(use_a=True, mode_a=ma, min_score_a=msa, mode_b="centroid", min_score_b=0.0, sep=None))
        for mb, msb in itertools.product(["centroid", "prod"], [0.1, 0.2, 0.3, 0.4]):
            for sep in [8, 12, 16, 20, 25]:
                grid.append(dict(use_a=True, mode_a=ma, min_score_a=msa, mode_b=mb, min_score_b=msb, sep=sep))
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 12) as pool, open(sys.argv[3], "w") as fo:
        for res in pool.imap_unordered(run, grid):
            fo.write(json.dumps(res) + "\n"); fo.flush()
