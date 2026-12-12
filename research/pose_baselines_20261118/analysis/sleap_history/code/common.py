"""Shared helpers: map the August 2026 SLEAP study's validation frames to the campaign's val uids,
and score predictions with both evaluators (harness rule and the old study's rule)."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

B = Path("$CAMPAIGN")
OLD = Path("$HOME/Documents/DeepNoodleTracker/runs/sleap_noodle_benchmark")
sys.path.insert(0, str(B / "core_snapshot"))
from deepstarnoodles.evaluate_decode import match_arms  # noqa: E402  (harness rule)


def load_val():
    return [json.loads(l) for l in open(B / "data" / "val.jsonl")]


def load_old_manifest():
    return json.load(open(OLD / "dataset" / "validation.manifest.json"))["frames"]


def map_old_to_uid(rows, frames):
    """old image_path -> current uid. Match on group, original size and the set of arm base points."""
    by_key = {}
    for r in rows:
        by_key.setdefault((r["split_group_id"], tuple(r["orig_size"])), []).append(r)
    out = {}
    for f in frames:
        cands = by_key.get((f["split_group_id"], (f["width"], f["height"])), [])
        if not cands:  # 19 val frames had their group id renamed in the frozen release: match on size + geometry
            cands = [r for r in rows if tuple(r["orig_size"]) == (f["width"], f["height"])]
        s = np.array([512.0 / f["width"], 512.0 / f["height"]])
        old_b = np.array([np.asarray(i["points"])[0] * s for i in f["instances"]]).reshape(-1, 2)
        best, bd = None, 1e9
        for r in cands:
            new_b = np.array([a[0] for a in r["arms_gt"]]).reshape(-1, 2)
            if len(new_b) == 0 or len(old_b) == 0:
                d = 0.0 if len(new_b) == len(old_b) else 1e6
            else:
                D = np.linalg.norm(old_b[:, None] - new_b[None], axis=-1)
                d = float(D.min(1).mean() + D.min(0).mean()) + 50 * abs(len(new_b) - len(old_b))
            if d < bd:
                best, bd = r, d
        out[str(Path(f["image_path"]).resolve())] = (best["uid"] if best else None, bd)
    return out


def harness_score(preds, rows):
    """preds: uid -> list of (N,2) arrays in 512 px. Exactly harness/score.py's pooled P/R/F1."""
    tp = fp = fn = 0
    ch = []
    for r in rows:
        gt = [np.asarray(g, np.float32) for g in r["arms_gt"]]
        dec = [np.asarray(d, np.float32).reshape(-1, 2) for d in preds.get(r["uid"], [])]
        dec = [d for d in dec if len(d) >= 2]
        m = match_arms(dec, gt, 8.0)
        tp += m["tp"]; fp += m["fp"]; fn += m["fn"]
        ch += [c for _, _, c in m["matches"]]
    return prf(tp, fp, fn, ch)


def _chamfer(a, b):
    D = np.linalg.norm(a[:, None] - b[None], axis=-1)
    return 0.5 * (D.min(1).mean() + D.min(0).mean())


def old_rule_score(preds, frames, uid_of, densify=False):
    """The August study's rule (scripts/sleap/evaluate_noodles.py + sleap_benchmark/evaluation.py):
    truth = the 20 canonical nodes scaled to 512 (not densified), prediction curve as given,
    Hungarian assignment on symmetric Chamfer, then pairs above 8 px dropped."""
    tp = fp = fn = 0
    ch = []
    for f in frames:
        s = np.array([512.0 / f["width"], 512.0 / f["height"]], np.float32)
        truths = [np.asarray(i["points"], np.float32) * s for i in f["instances"]]
        uid = uid_of[str(Path(f["image_path"]).resolve())][0]
        curves = [np.asarray(d, np.float32).reshape(-1, 2) for d in preds.get(uid, [])]
        curves = [c for c in curves if len(c) >= 2]
        if densify:
            curves = [resample(c, 2.0).astype(np.float32) for c in curves]
        if curves and truths:
            C = np.array([[_chamfer(c, t) for t in truths] for c in curves], np.float32)
            ri, ci = linear_sum_assignment(C)
            m = [(i, j) for i, j in zip(ri, ci) if C[i, j] <= 8.0]
            ch += [float(C[i, j]) for i, j in m]
        else:
            m = []
        tp += len(m); fp += len(curves) - len(m); fn += len(truths) - len(m)
    return prf(tp, fp, fn, ch)


def prf(tp, fp, fn, ch):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "chamfer_median_px": round(float(np.median(ch)), 3) if ch else None}


def resample(poly, spacing=2.0):
    poly = np.asarray(poly, np.float64)
    if len(poly) < 2:
        return poly
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-9])
    poly = poly[keep]
    if len(poly) < 2:
        return poly
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))])
    n = max(int(np.ceil(s[-1] / spacing)) + 1, 2)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, poly[:, 0]), np.interp(t, s, poly[:, 1])], 1)
