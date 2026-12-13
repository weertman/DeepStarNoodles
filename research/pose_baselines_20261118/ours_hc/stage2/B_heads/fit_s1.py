#!/usr/bin/env python3
"""Refit the stage-1 HistGB parts (rescore arm x2, pair, EndFix x4; unchanged hyper-parameters, s1fit/fitting.py)
on collected TRAIN candidates, optionally with head outputs as extra features.

    fit_s1.py --data data/A.pkl [data/B.pkl ...] --out runs/NAME/models.pkl [--heads runs/H --heads-split NAME]
EndFix rows: WIDE candidates within 8 px (min scorer cost) of a GT; features assembled on that subset of the crop
(approximates the selected set the corrector sees at apply time); targets = GT end - end in the local frame.
"""
import argparse, pickle, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; S2 = HERE.parent
for p in (S2.parent.parent / "core_snapshot", S2.parent, S2, HERE):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
from threadpoolctl import threadpool_limits  # noqa
from s1fit import fitting, endfix  # noqa
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa


def endfix_rows(D, extra=None):
    rows = {}
    for e in ("base", "tip"):
        Xs, Ys = [], []; o = 0
        for c in D["crops"]:
            n = c["n"]
            if not n: continue
            mc = c["C"].min(1) if c["C"].size else np.full(n, 99.)
            m = mc <= 8
            if m.any():
                A = [a for a, k in zip(c["arms"], m) if k]
                X = endfix.features_from_samples(A, c["smp"][e][m], e)
                if extra is not None: X = np.column_stack([X, extra[e][o:o + n][m]])
                Xs.append(X); Ys.append(D["A"]["tgt"][e][o:o + n][m])
            o += n
        rows[e] = (np.concatenate(Xs), np.concatenate(Ys))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--no-endfix", action="store_true")
    a = ap.parse_args(); t0 = time.time()
    crops, rows = [], {"base": ([], []), "tip": ([], [])}
    for p in a.data:
        D = pickle.load(open(HERE / p, "rb"))
        crops += [c for c in D["crops"]]
        if not a.no_endfix:
            r = endfix_rows(D)
            for e in r: rows[e][0].append(r[e][0]); rows[e][1].append(r[e][1])
        del D
    with threadpool_limits(1):
        arm, pair, info = fitting.fit_rescore(crops)
        print(f"rescore {time.time() - t0:.0f}s {info}", flush=True)
        ef = None
        if not a.no_endfix:
            R = {e: (np.concatenate(rows[e][0]), np.concatenate(rows[e][1])) for e in rows}
            ef = fitting.fit_endfix(R); info["endfix_rows"] = int(len(R["base"][0]))
            print(f"endfix rows {len(R['base'][0])} {time.time() - t0:.0f}s", flush=True)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(arm=arm, pair=pair, endfix=ef, info=info, data=a.data), open(out, "wb"))
    print(f"-> {out} {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
