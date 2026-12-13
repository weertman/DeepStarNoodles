"""Round 3: replace each selected candidate by the score-weighted medoid of its neighbourhood in the pool."""
import numpy as np, cv2, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from consensus import pair_chamfer


def select_medoid(polys, s, thr, nms_frac=0.3, nms_r=3, rad=10.0, sig=5.0, pw=1.0, mode="medoid", C=None):
    n = len(polys)
    if n == 0:
        return []
    if C is None:
        C = pair_chamfer(polys)
    np.fill_diagonal(C, 0.0)
    W = np.exp(-C ** 2 / (2 * sig * sig)) * (s[None, :] ** pw)   # support of j from i: row j, col i
    sup = (W * (C <= rad)).sum(1)
    m = np.zeros((512, 512), np.uint8); out = []
    for k in np.argsort(-s):
        if s[k] < thr:
            break
        nb = np.nonzero(C[k] <= rad)[0]
        j = nb[np.argmax(sup[nb])] if mode == "medoid" else k
        q = polys[j]
        qi = np.clip(np.round(q).astype(int), 0, 511)
        if m[qi[:, 1], qi[:, 0]].mean() > nms_frac:
            continue
        out.append(q)
        cv2.polylines(m, [np.round(q).astype(np.int32)], False, 1, thickness=2 * nms_r + 1)
    return out
