"""Per-arm features for a GT-free arm-quality filter (fitted on train1000 only).

Geometry of the finished polyline, the tracer's own scores, Hydra support/centreline sampled along the
polyline, and overlap with the other arms of the same crop (duplicates / fragments).
"""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.distance import cdist
import sys
sys.path.insert(0, "$CAMPAIGN/core_snapshot")
from deepstarnoodles.dataset import _resample_polyline

STOPS = ["base", "loop", "bounds", "max_length", "max_steps", "lost"]


def _samp(img, p):
    return map_coordinates(img, [p[:, 1], p[:, 0]], order=1, mode="constant", cval=0.0)


def crop_features(arms, maps):
    """arms: tracer dicts of one crop; maps: (4,H,W) [support, centreline, dx, dy] activated.
    Returns (n_arms, F) float32 array."""
    n = len(arms)
    if n == 0:
        return np.zeros((0, len(FEATURE_NAMES)), np.float32)
    P = [_resample_polyline(np.asarray(a["polyline"], np.float32), spacing=2.0).astype(np.float64) for a in arms]
    L = np.array([a["length_px"] for a in arms], float)
    ident = np.stack([np.asarray(a["identity"], float) for a in arms])
    med_len = np.median(L)
    # pairwise one-sided mean distances (i -> j): mean over points of i of min distance to j
    one = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(n):
            if i != j:
                one[i, j] = cdist(P[i], P[j]).min(1).mean()
    sym = 0.5 * (one + one.T)
    idd = np.linalg.norm(ident[:, None] - ident[None], axis=2)
    allpts = np.concatenate(P)
    cen = allpts.mean(0)
    F = []
    for i, a in enumerate(arms):
        p = P[i]
        s = _samp(maps[0], p); c = _samp(maps[1], p)
        seg = np.diff(p, axis=0)
        arc = np.linalg.norm(seg, axis=1).sum()
        chord = np.linalg.norm(p[-1] - p[0])
        ang = np.arctan2(seg[:, 1], seg[:, 0])
        turn = np.abs(np.angle(np.exp(1j * np.diff(ang)))) if len(ang) > 1 else np.zeros(1)
        # tangent agreement with the Hydra direction field (dx,dy point base->tip? use |cos|)
        t = seg / (np.linalg.norm(seg, axis=1, keepdims=True) + 1e-9)
        mid = 0.5 * (p[1:] + p[:-1])
        fdx, fdy = _samp(maps[2], mid), _samp(maps[3], mid)
        fn = np.sqrt(fdx ** 2 + fdy ** 2) + 1e-9
        cosang = (t[:, 0] * fdx + t[:, 1] * fdy) / fn
        others = [j for j in range(n) if j != i]
        if others:
            j1 = min(others, key=lambda j: one[i, j])
            j2 = min(others, key=lambda j: sym[i, j])
            longer_close = sum(1 for j in others if one[i, j] < 4 and L[j] > L[i])
            any_close = sum(1 for j in others if one[i, j] < 4)
            f_dup = [one[i, j1], one[j1, i], sym[i, j2], L[j1] / max(L[i], 1), idd[i, j1], float(L[j1] > L[i]),
                     longer_close, any_close, min(one[i, j] for j in others if L[j] > L[i]) if any(L[j] > L[i] for j in others) else 50.0]
        else:
            f_dup = [50.0, 50.0, 50.0, 0.0, 10.0, 0.0, 0, 0, 50.0]
        f_dup = [min(x, 50.0) for x in f_dup]
        stop = a["stop_reason"]
        rb = np.linalg.norm(p[0] - cen); rt = np.linalg.norm(p[-1] - cen)
        F.append([
            a["tip_score"], a["base_score"], float(a["base_score"] > 0), a["state_confidence"], a["mean_step_cost"],
            L[i], L[i] / max(med_len, 1), a["steps"], chord / max(arc, 1e-6), turn.mean(), turn.max(),
            s.mean(), s.min(), np.percentile(s, 10), (s > 0.5).mean(), c.mean(), np.percentile(c, 10), (c > 0.3).mean(),
            s[:3].mean(), s[-3:].mean(), c[:3].mean(), c[-3:].mean(),
            np.mean(cosang), np.percentile(cosang, 10),
            rb, rt, rt - rb, n, *f_dup, *[float(stop == k) for k in STOPS],
        ])
    return np.asarray(F, np.float32)


FEATURE_NAMES = (["tip_score", "base_score", "has_base", "state_conf", "step_cost", "length", "len_rel", "steps",
                  "straightness", "turn_mean", "turn_max", "sup_mean", "sup_min", "sup_p10", "sup_frac", "cl_mean",
                  "cl_p10", "cl_frac", "sup_base", "sup_tip", "cl_base", "cl_tip", "dir_cos_mean", "dir_cos_p10",
                  "r_base", "r_tip", "r_diff", "n_arms",
                  "nn_one", "nn_one_rev", "nn_sym", "nn_len_ratio", "nn_idd", "nn_longer", "n_longer_close",
                  "n_close", "nn_one_longer"] + [f"stop_{k}" for k in STOPS])


EXTRA_NAMES = ["emb_d_mean", "emb_d_p90", "emb_d_tipq", "emb_d_baseq", "emb_frac_far", "tip_heat_end", "base_heat_end",
               "mouth_dist_base", "mouth_dist_tip", "mouth_max", "sup_mean_disk", "cl_ridge_dist"]


def extra_features(arms, raw):
    """raw: (18,H,W) Hydra logits (torch or numpy). Embedding consistency, endpoint heat, mouth geometry."""
    raw = np.asarray(raw, np.float32)
    sig = lambda x: 1.0 / (1.0 + np.exp(-x))
    emb = raw[10:18]
    mouth = sig(raw[5])
    my, mx = np.unravel_index(np.argmax(mouth), mouth.shape)
    mmax = float(mouth[my, mx])
    out = []
    for a in arms:
        p = _resample_polyline(np.asarray(a["polyline"], np.float32), spacing=2.0).astype(np.float64)
        E = np.stack([_samp(e, p) for e in emb], 1)  # (N,8)
        ref = np.median(E[len(E) // 2:], 0)  # distal half identity (tip side is reliable)
        d = np.linalg.norm(E - ref, axis=1)
        q = max(1, len(d) // 4)
        tip_h = float(sig(_samp(raw[9], p[-1:]))[0]); base_h = float(sig(_samp(raw[8], p[:1]))[0])
        # off-ridge distance: centreline value at the trace vs best within 3 px laterally (cheap proxy)
        cl = sig(_samp(raw[1], p))
        out.append([d.mean(), np.percentile(d, 90), d[-q:].mean(), d[:q].mean(), (d > 1.0).mean(), tip_h, base_h,
                    np.hypot(p[0, 0] - mx, p[0, 1] - my), np.hypot(p[-1, 0] - mx, p[-1, 1] - my), mmax,
                    float(sig(_samp(raw[0], p)).mean()), float((cl < 0.2).mean())])
    return np.asarray(out, np.float32).reshape(len(arms), len(EXTRA_NAMES))
