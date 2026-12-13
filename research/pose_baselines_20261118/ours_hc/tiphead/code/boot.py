#!/usr/bin/env python3
"""Paired group bootstrap of F1 differences between two val prediction files (eval_tracer.py outputs).

    $PY boot.py runs/A/val_preds.json runs/B/val_preds.json [--draws 2000] [--tols 4,8]

Resamples split_group_id groups of val with replacement (same draw for A and B), pools TP/FP/FN, and reports
F1(B) - F1(A) with a 95% percentile interval and P(delta <= 0) per tolerance (paper matcher).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path[:0] = ["$CAMPAIGN/ours_hc", str(HERE)]
import hc  # noqa: E402
from s1fit import ev  # noqa: E402


def counts(preds, tols):
    G = ev.gt("val"); rows = hc.rows("val"); out = np.zeros((len(rows), len(tols), 3))
    for k, r in enumerate(rows):
        ps = [np.asarray(p, float).reshape(-1, 2) for p in preds[r["uid"]]]
        ps = [p for p in ps if len(p) >= 2]
        out[k] = ev.match_counts(ev.cost(ps, G[r["uid"]]), tols)
    return out, np.array([r["split_group_id"] for r in rows])


def f1(c):
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--draws", type=int, default=2000); ap.add_argument("--tols", default="4,8"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); tols = tuple(float(t) for t in a.tols.split(","))
    ca, g = counts(json.load(open(a.a)), tols); cb, _ = counts(json.load(open(a.b)), tols)
    ug, inv = np.unique(g, return_inverse=True)
    ga = np.zeros((len(ug),) + ca.shape[1:]); gb = np.zeros_like(ga)
    np.add.at(ga, inv, ca); np.add.at(gb, inv, cb)
    rng = np.random.default_rng(a.seed); idx = rng.integers(0, len(ug), (a.draws, len(ug)))
    da = f1(ga[idx].sum(1)); db = f1(gb[idx].sum(1)); d = db - da
    res = {}
    for k, t in enumerate(tols):
        res[f"f1_{t:g}"] = dict(a=round(float(f1(ga.sum(0))[k]), 4), b=round(float(f1(gb.sum(0))[k]), 4),
                                delta=round(float(f1(gb.sum(0))[k] - f1(ga.sum(0))[k]), 4),
                                ci95=[round(float(np.percentile(d[:, k], 2.5)), 4), round(float(np.percentile(d[:, k], 97.5)), 4)],
                                p_le0=round(float((d[:, k] <= 0).mean()), 3))
    print(json.dumps(dict(a=a.a, b=a.b, groups=int(len(ug)), draws=a.draws, **res)))


if __name__ == "__main__":
    main()
