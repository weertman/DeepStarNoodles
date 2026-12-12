#!/usr/bin/env python3
"""Score predicted arm polylines exactly as the paper does.

    python score.py --pred preds.json [--split val] [--out metrics.json]

preds.json: {"<uid>": [[[x, y], ...], ...], ...}  arm polylines in 512x512 crop pixels (any direction).
Every uid of the split must be present (an empty list means no arms).
Matching: deepstarnoodles.evaluate_decode.match_arms, symmetric mean nearest-neighbour Chamfer <= 8 px,
predictions resampled every 2 px, greedy closest-first one-to-one.
The test split is refused unless TEST_UNLOCKED exists next to the test labels (created only for the
final, frozen readout).
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for core in (Path("$DSN_REPO/CORE"), ROOT / "core_snapshot"):
    if core.exists():
        sys.path.insert(0, str(core))
from deepstarnoodles.evaluate_decode import match_arms  # noqa: E402

TOL = 8.0

def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--out")
    a = ap.parse_args()
    labels = (ROOT / "data" / "val.jsonl") if a.split == "val" else (ROOT / "test_locked" / "test.jsonl")
    if a.split == "test" and not (labels.parent / "TEST_UNLOCKED").exists():
        sys.exit("test split is locked")
    rows = [json.loads(l) for l in open(labels)]
    pred = json.load(open(a.pred))
    missing = [r["uid"] for r in rows if r["uid"] not in pred]
    if missing:
        sys.exit(f"{len(missing)} crops missing from predictions, e.g. {missing[:3]}")
    tot = np.zeros(3); groups = defaultdict(lambda: np.zeros(3)); strata = defaultdict(lambda: np.zeros(3))
    fam = defaultdict(lambda: np.zeros(3)); chamfers = []; exact = 0; count_err = []
    for r in rows:
        gt = [np.asarray(g, np.float32) for g in r["arms_gt"]]
        dec = [np.asarray(d, np.float32).reshape(-1, 2) for d in pred[r["uid"]]]
        dec = [d for d in dec if len(d) >= 2]
        m = match_arms(dec, gt, TOL)
        v = np.array([m["tp"], m["fp"], m["fn"]], float)
        tot += v; groups[r["split_group_id"]] += v
        n = len(gt); strata["3-7" if n <= 7 else "8-12" if n <= 12 else "13+"] += v
        fam["rig_stardome" if r["source_family"] == "stardome" else "rig_startrack" if r["source_family"] == "startrack_usb2" else "development"] += v
        chamfers += [c for _, _, c in m["matches"]]
        exact += int(len(dec) == n); count_err.append(abs(len(dec) - n))
    p, r_, f = prf(*tot)
    gf = [prf(*g)[2] for g in groups.values()]
    res = {"split": a.split, "crops": len(rows), "arms_gt": int(tot[0] + tot[2]), "tp": int(tot[0]), "fp": int(tot[1]), "fn": int(tot[2]),
           "precision": round(p, 4), "recall": round(r_, 4), "f1": round(f, 4), "group_macro_f1": round(float(np.mean(gf)), 4),
           "groups": len(gf), "chamfer_median_px": round(float(np.median(chamfers)), 3) if chamfers else None,
           "chamfer_mean_px": round(float(np.mean(chamfers)), 3) if chamfers else None,
           "arm_count_exact": round(exact / len(rows), 4), "arm_count_mae": round(float(np.mean(count_err)), 3),
           "by_arm_count": {k: dict(zip(("precision", "recall", "f1"), [round(x, 4) for x in prf(*v)])) for k, v in sorted(strata.items())},
           "by_source": {k: dict(zip(("precision", "recall", "f1"), [round(x, 4) for x in prf(*v)])) for k, v in sorted(fam.items())}}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
