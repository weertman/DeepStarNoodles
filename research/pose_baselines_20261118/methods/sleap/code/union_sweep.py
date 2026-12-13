#!/usr/bin/env python3
"""Union of two top-down pipelines (e.g. n4- and n5-anchored), swept offline from raw dumps of sweep.py --dump.

    python union_sweep.py --a a.pkl --b b.pkl --grid '{"min_score_a":[..],"min_score_b":[..],"union_bias":[..],"dedup_px":[..]}' --out x.jsonl
Arms of B get score + union_bias and are pooled with A's before dedup (the same rule as predictor.py `union`).
score_mode / min_nodes are fixed per pipeline (score_mode_a/b, min_nodes, default prod / 3)."""
import argparse, itertools, json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import predictor as P
from sweep_score import score

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
ap.add_argument("--grid", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); grid = json.loads(a.grid)
RA = pickle.load(open(a.a, "rb")); RB = pickle.load(open(a.b, "rb"))


def mk(ms, mode, mn=3, dd=0.0):
    q = P.Predictor.__new__(P.Predictor)
    q.min_nodes, q.min_score, q.min_length, q.smooth, q.dedup = mn, ms, 0.0, "none", dd
    q.merge_frag, q.as_select, q.score_mode = False, "best", mode
    return q


keys = list(grid)
with open(a.out, "a") as fo:
    for vals in itertools.product(*[grid[k] for k in keys]):
        c = dict(zip(keys, vals))
        qa = mk(c.get("min_score_a", 0.1), c.get("score_mode_a", "prod"), c.get("min_nodes", 3), c.get("dedup_px", 6))
        qb = mk(c.get("min_score_b", 0.1), c.get("score_mode_b", "prod"), c.get("min_nodes", 3))
        bias = c.get("union_bias", 0.0)
        preds = []
        for ra, rb in zip(RA, RB):
            arms = qa._postprocess(*ra) + ([(x[0] + bias,) + tuple(x[1:]) for x in qb._postprocess(*rb)] if c.get("use_b", True) else [])
            preds.append(qa._dedup(arms))
        res = {"a": a.a, "b": a.b, **c, **score(preds)}
        fo.write(json.dumps(res) + "\n"); print(json.dumps(res), flush=True)
