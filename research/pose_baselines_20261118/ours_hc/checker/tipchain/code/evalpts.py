"""Tip point evaluation on VALIDATION with the keypoint track's protocol (kp.evaluate_points: one-to-one matching per
crop, radii 2/4/6/8, predicted points inside ignore polygons dropped; threshold chosen on val by max F1@4)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kp  # noqa: E402  (copy of keypoints/code/kp.py)

THR = [0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]
_G = None


def G():
    global _G
    if _G is None: _G = kp.gt()
    return _G


def at(pred, thr):
    return {u: v[v[:, 2] >= thr] for u, v in pred.items()}


def prf(pred, radii=(2, 4, 6, 8)):
    return kp.evaluate_points(pred, G(), "tip", radii=radii)


def sweep(pred, thrs=THR):
    rows = []
    for t in thrs:
        e = prf(at(pred, t), radii=(2, 4, 8))["prf"]
        rows.append(dict(thr=t, **{f"{k}{r}": e[r][k] for r in (2, 4, 8) for k in ("p", "r", "f1")}, npred=e[4]["npred"]))
    return rows


def recall_at_precision(rows, p_target, r=8):
    """Max recall@r over the sweep among thresholds with precision@r >= p_target (None if none)."""
    ok = [x[f"r{r}"] for x in rows if x[f"p{r}"] >= p_target]
    return max(ok) if ok else None


def full_report(pred, thrs=THR):
    rows = sweep(pred, thrs)
    b4 = max(rows, key=lambda x: x["f14"])
    t = b4["thr"]
    e = prf(at(pred, t))
    ST = kp.strata(G(), "tip")
    st = {}
    for sname, lab in (("len", kp.LEN_LAB), ("crowd", kp.CROWD_LABS["tip"])):
        st[sname] = {l: dict(n=int((ST[sname] == b).sum()), r4=round(float(e["matched"][4][ST[sname] == b].mean()), 4),
                             r8=round(float(e["matched"][8][ST[sname] == b].mean()), 4)) for b, l in enumerate(lab)}
    d8 = e["err8"]
    return dict(best_thr=t, prf={r: e["prf"][r] for r in (2, 4, 6, 8)}, strata=st, sweep=rows,
                err8_median=round(float(np.median(d8)), 2) if len(d8) else None,
                best_f1_8=max(x["f18"] for x in rows), rmax8=max(x["r8"] for x in rows),
                r8_at_p0854=recall_at_precision(rows, 0.854), r8_at_p0615=recall_at_precision(rows, 0.615))


def line(rep, name):
    p = rep["prf"]
    return (f"{name}: thr {rep['best_thr']} " + " ".join(f"@{r}:{p[r]['p']:.3f}/{p[r]['r']:.3f}/{p[r]['f1']:.3f}" for r in (2, 4, 6, 8))
            + f" | bestF1@8 {rep['best_f1_8']:.3f} R8max {rep['rmax8']:.3f} R8@P.854 {rep['r8_at_p0854']} R8@P.615 {rep['r8_at_p0615']}"
            + f" | short<40 r8 {rep['strata']['len']['<40']['r8']} 40-80 r8 {rep['strata']['len']['40-80']['r8']}"
            + f" crowd<10 r8 {rep['strata']['crowd']['<10']['r8']} 10-20 r8 {rep['strata']['crowd']['10-20']['r8']}")
