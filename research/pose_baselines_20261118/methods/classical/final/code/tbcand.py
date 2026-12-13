"""Round 6: disc-free candidate arms from the px33 maps: minimal paths (cost 1 / (0.05 + arm-centre map)) from every
tip-map peak back to the nearest base-map peak (one multi-source Dijkstra per crop). Hypothesis: in side / fan views
the decoder disc is misplaced and 93% of false positives start > 15 px from the GT base; arms anchored on base-map
peaks do not depend on the disc centre."""
import numpy as np
import cv2


def peaks(M, thr, win=9):
    m = (M >= thr) & (M == cv2.dilate(M, np.ones((win, win), np.uint8)))
    ys, xs = np.nonzero(m)
    o = np.argsort(-M[ys, xs])
    return np.stack([ys[o], xs[o]], 1)[:40]


def tb_paths(R, T, Bm, t_tip=0.35, t_base=0.35, min_len=15.0, k_base=1):
    from skimage.graph import MCP_Geometric
    tp = peaks(T, t_tip); bp = peaks(Bm, t_base)
    if len(tp) == 0 or len(bp) == 0:
        return []
    cost = 1.0 / (0.05 + np.clip(R, 0, 1)) ** 1.0
    out = []
    srcs = [bp] if k_base == 1 else [bp] + [bp[i:i + 1] for i in range(min(len(bp), k_base))]
    for S in srcs:
        m = MCP_Geometric(cost)
        m.find_costs([tuple(p) for p in S])
        for t in tp:
            path = np.array(m.traceback(tuple(t)), np.float32)[:, ::-1]  # (x, y), base -> tip
            if len(path) < 3:
                continue
            L = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
            if L < min_len:
                continue
            k = max(1, int(round(len(path) / max(L / 3.0, 1))))
            q = path[::k]
            if np.linalg.norm(q[-1] - path[-1]) > 0:
                q = np.vstack([q, path[-1:]])
            if len(q) >= 5:  # light smoothing of the pixel staircase
                qs = q.copy(); qs[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4; q = qs
            out.append(q.astype(np.float32))
    return out
