#!/usr/bin/env python3
"""Independent paired group bootstrap (checker). Written from scratch; uses only the harness scorer's CORE matcher pieces.

    pboot.py --pair NAME CONTROL_PREDS CANDIDATE_PREDS [--pair ...] --out results.json

Per val crop: CORE `chamfer` (symmetric mean NN) between each prediction (resampled every 2 px, CORE `_resample_polyline`)
and each arms_gt polyline; greedy closest-first one-to-one at tol 4 and tol 8 (= harness score.py match_arms).
Counts pooled per split_group_id; 2000 draws of groups with replacement, the same draw for both files of a pair.
Reports F1 of each, delta (candidate - control), 95% percentile CI, P(delta <= 0).
"""
import argparse, json, sys, hashlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np
B = Path("$CAMPAIGN")
sys.path.insert(0, str(B / "core_snapshot"))
from deepstarnoodles.evaluate_decode import chamfer, _resample_polyline  # noqa: E402
TOLS = (4.0, 8.0)
ROWS = [json.loads(l) for l in open(B / "data/val.jsonl")]
GT = {r["uid"]: [np.asarray(g, np.float32) for g in r["arms_gt"]] for r in ROWS}
CACHE = Path(__file__).resolve().parent.parent / "counts"; CACHE.mkdir(exist_ok=True)


def crop_counts(args):
    uid, polys = args
    dec = [np.asarray(d, np.float32).reshape(-1, 2) for d in polys]
    dec = [d for d in dec if len(d) >= 2]
    gt = GT[uid]
    pairs = sorted((chamfer(_resample_polyline(d, spacing=2.0), g), i, j) for i, d in enumerate(dec) for j, g in enumerate(gt))
    out = []
    for tol in TOLS:
        ud, ug, tp = set(), set(), 0
        for c, i, j in pairs:
            if c > tol or i in ud or j in ug:
                continue
            ud.add(i); ug.add(j); tp += 1
        out.append((tp, len(dec) - tp, len(gt) - tp))
    return out


def counts(path, pool):
    h = hashlib.md5(Path(path).read_bytes()).hexdigest()[:12]
    f = CACHE / f"{h}.npy"
    if f.exists():
        return np.load(f)
    pred = json.load(open(path))
    assert all(r["uid"] in pred for r in ROWS), path
    c = np.array(pool.map(crop_counts, [(r["uid"], pred[r["uid"]]) for r in ROWS], chunksize=8), float)  # (crops, tols, 3)
    np.save(f, c)
    return c


def f1(c):
    return 2 * c[..., 0] / np.maximum(2 * c[..., 0] + c[..., 1] + c[..., 2], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs=3, action="append", required=True, metavar=("NAME", "CONTROL", "CANDIDATE"))
    ap.add_argument("--draws", type=int, default=2000); ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--procs", type=int, default=12); ap.add_argument("--out")
    a = ap.parse_args()
    g = np.array([r["split_group_id"] for r in ROWS]); ug, inv = np.unique(g, return_inverse=True)
    idx = np.random.default_rng(a.seed).integers(0, len(ug), (a.draws, len(ug)))
    res = []
    with Pool(a.procs) as pool:
        for name, pa, pb in a.pair:
            ca, cb = counts(pa, pool), counts(pb, pool)
            ga = np.zeros((len(ug),) + ca.shape[1:]); gb = np.zeros_like(ga)
            np.add.at(ga, inv, ca); np.add.at(gb, inv, cb)
            d = f1(gb[idx].sum(1)) - f1(ga[idx].sum(1))
            row = dict(name=name, control=pa, candidate=pb, groups=int(len(ug)), draws=a.draws)
            for k, t in enumerate(TOLS):
                fa, fb = float(f1(ga.sum(0))[k]), float(f1(gb.sum(0))[k])
                row[f"tol{t:g}"] = dict(control=round(fa, 4), candidate=round(fb, 4), delta=round(fb - fa, 4),
                                        ci95=[round(float(np.percentile(d[:, k], q)), 4) for q in (2.5, 97.5)],
                                        p_le0=round(float((d[:, k] <= 0).mean()), 4))
            print(json.dumps(row), flush=True); res.append(row)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
