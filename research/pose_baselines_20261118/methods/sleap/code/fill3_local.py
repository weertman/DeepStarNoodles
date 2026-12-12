#!/usr/bin/env python3
"""n4/n5 merge union (predictor.py union_mode merge) plus a third, bottom-up fill source (CPU, offline dumps).
    python fill3_local.py n4.pkl n5.pkl bu.pkl out.jsonl [workers]"""
import itertools, json, pickle, sys
from multiprocessing import Pool
from pathlib import Path
from collections import defaultdict
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
BASE = HERE.parents[2]; sys.path.insert(0, str(BASE / "core_snapshot"))
import predictor as P
from deepstarnoodles.evaluate_decode import match_arms
rows = [json.loads(l) for l in open(BASE / "data" / "val.jsonl")]
RA, RB, RC = [pickle.load(open(p, "rb")) for p in sys.argv[1:4]]


def mk(ms, mode, nodes=3):
    q = P.Predictor.__new__(P.Predictor); q.min_nodes, q.min_score, q.min_length, q.smooth, q.dedup = nodes, ms, 0.0, "none", 6
    q.merge_frag, q.as_select, q.score_mode = False, "best", mode; return q


a = mk(0.07, "prod"); b = mk(0.125, "prod"); a.sub = b; a.union_mode = "merge"; a.union_sep = 8.0
a.merge_T, a.merge_g, a.merge_wb = 8.0, 2.0, 0.5
b._predict_scored = lambda imgs: [b._postprocess(*r) for r in RB]
BASEARMS = a._merge_union([a._postprocess(*r) for r in RA], None)


def run(c):
    q = mk(c["ms"], "centroid", c["nodes"]); tot = np.zeros(3); groups = defaultdict(lambda: np.zeros(3)); added = 0
    for r, arms, rc in zip(rows, BASEARMS, RC):
        arms = list(arms); dense = [P._resample(np.asarray(p, float)) for p in arms]
        if c["sep"] > 0:
            for p in q._dedup(q._postprocess(*rc)):
                rp = P._resample(np.asarray(p, float))
                if all(P._sym_chamfer(rp, x) > c["sep"] for x in dense):
                    arms.append(p); dense.append(rp); added += 1
        m = match_arms([np.asarray(p, np.float32) for p in arms], [np.asarray(g, np.float32) for g in r["arms_gt"]], 8.0)
        v = np.array([m["tp"], m["fp"], m["fn"]], float); tot += v; groups[r["split_group_id"]] += v
    f = lambda x: 2 * x[0] / (2 * x[0] + x[1] + x[2]) if x[0] else 0.0
    return {**c, "added": added, "precision": round(tot[0] / (tot[0] + tot[1]), 4), "recall": round(tot[0] / (tot[0] + tot[2]), 4),
            "f1": round(f(tot), 4), "group_macro_f1": round(float(np.mean([f(g) for g in groups.values()])), 4)}


if __name__ == "__main__":
    grid = [dict(ms=0, nodes=3, sep=0)] + [dict(ms=ms, nodes=n, sep=s) for ms, n, s in
                                           itertools.product([1.5, 2.5, 3.5, 4.5, 5.5], [5, 6, 7], [8, 12, 20])]
    with Pool(int(sys.argv[5]) if len(sys.argv) > 5 else 12) as pool, open(sys.argv[4], "w") as fo:
        for res in pool.imap_unordered(run, grid):
            fo.write(json.dumps(res) + "\n"); fo.flush()
