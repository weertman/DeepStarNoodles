"""Local copy of the paper's matching rule (harness score.py imports torch via core_snapshot; this venv has no torch).
Numerically equivalent: arc-length resampling every 2 px, symmetric mean NN Chamfer, greedy closest-first."""
import numpy as np

def resample(pts, spacing=2.0):
    pts = np.asarray(pts, np.float32)
    if len(pts) < 2:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)]); total = float(cum[-1])
    if total <= 1e-6:
        return pts[:1]
    d = np.arange(0.0, total, spacing, dtype=np.float32)
    if len(d) == 0 or float(d[-1]) < total:
        d = np.concatenate([d, [total]])
    return np.stack([np.interp(d, cum, pts[:, 0]), np.interp(d, cum, pts[:, 1])], 1).astype(np.float32)

def chamfer(a, b):
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    return 0.5 * (float(np.sqrt(d2.min(axis=1)).mean()) + float(np.sqrt(d2.min(axis=0)).mean()))

def match_arms(decoded, gt, tol=8.0):
    pairs = []
    for i, d in enumerate(decoded):
        dd = resample(d)
        for j, g in enumerate(gt):
            pairs.append((chamfer(dd, g), i, j))
    pairs.sort(); ud, ug, m = set(), set(), []
    for c, i, j in pairs:
        if c > tol or i in ud or j in ug:
            continue
        m.append((i, j, c)); ud.add(i); ug.add(j)
    return {"matches": m, "tp": len(m), "fp": len(decoded) - len(m), "fn": len(gt) - len(m)}
