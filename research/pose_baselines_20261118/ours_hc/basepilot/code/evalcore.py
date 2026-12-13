"""Fast val monitor (approximate scorer: 100-point curves, no 2-px resampling) and greedy matcher; copied from stage 0."""
from __future__ import annotations
import numpy as np, torch


def greedy(C, tol):
    if C.size == 0:
        return []
    order = np.argsort(C, axis=None, kind="stable"); ud, ug, out = set(), set(), []
    for f in order:
        i, j = divmod(int(f), C.shape[1]); c = C[i, j]
        if c > tol:
            break
        if i in ud or j in ug:
            continue
        out.append((i, j, float(c))); ud.add(i); ug.add(j)
    return out


def monitor(cands, gts, taus=(0.03, 0.05, 0.07, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.4), tols=(4, 8)):
    """cands: per crop (pts (K,100,2) np, score (K,)); gts per crop list of (P,2). Approx scorer (no 2-px resampling)."""
    res = {}
    Cs = []
    for (pts, sc), gt in zip(cands, gts):
        if len(gt) == 0 or len(pts) == 0:
            Cs.append(np.zeros((len(pts), len(gt)))); continue
        P = torch.from_numpy(pts).cuda()
        D = [torch.cdist(P.reshape(-1, 2), torch.from_numpy(np.asarray(g, np.float32)).cuda()).reshape(len(pts), 100, -1) for g in gt]
        C = torch.stack([0.5 * (d.min(2).values.mean(1) + d.min(1).values.mean(1)) for d in D], 1)
        Cs.append(C.cpu().numpy())
    for tau in taus:
        for tol in tols:
            tp = fp = fn = 0
            for (pts, sc), gt, C in zip(cands, gts, Cs):
                keep = np.nonzero(sc >= tau)[0]
                m = greedy(C[keep], tol) if len(gt) else []
                tp += len(m); fp += len(keep) - len(m); fn += len(gt) - len(m)
            p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
            res[(tau, tol)] = (round(p, 4), round(r, 4), round(2 * p * r / max(p + r, 1e-9), 4))
    return res
