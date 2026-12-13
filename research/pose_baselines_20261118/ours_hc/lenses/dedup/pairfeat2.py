"""Symmetric pair features (short/long oriented) for a learned duplicate classifier."""
import numpy as np
PNAMES=["chamfer","ov_s","ov_l","tipdist","basedist","idd","minsep","tipoff_s","tipoff_l","baseoff_s","baseoff_l",
        "len_s","len_l","lenratio","nonov_s","nonov_l","ts_s","ts_l","hd_s","angle_tip"]
def _pt2poly(p, P):
    return float(np.sqrt(((P - p) ** 2).sum(-1)).min())
def feats(a, b):
    pa, pb = np.asarray(a["polyline"], float), np.asarray(b["polyline"], float)
    if len(pa) > len(pb): a, b, pa, pb = b, a, pb, pa   # a = short
    d = np.sqrt(((pa[:, None] - pb[None]) ** 2).sum(-1)); na, nb = d.min(1), d.min(0)
    def tan(p):
        k = min(3, len(p) - 1); v = p[-1] - p[-1 - k]; return v / (np.linalg.norm(v) + 1e-9)
    la, lb = a["length_px"], b["length_px"]
    return [0.5 * (na.mean() + nb.mean()), (na <= 4).mean(), (nb <= 4).mean(), float(np.linalg.norm(pa[-1] - pb[-1])),
            float(np.linalg.norm(pa[0] - pb[0])), float(np.linalg.norm(a["identity"] - b["identity"])), float(d.min()),
            na[-1], nb[-1], na[0], nb[0], la, lb, la / max(lb, 1e-6), (na > 4).mean() * la, (nb > 4).mean() * lb,
            a["tip_score"], b["tip_score"], float(na.max()), float(tan(pa) @ tan(pb))]
