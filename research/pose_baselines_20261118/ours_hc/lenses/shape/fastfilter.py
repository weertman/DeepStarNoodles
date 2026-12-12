"""Fast GT-free arm-quality filter for the published tracer output (post-processing only).

    from fastfilter import ArmFilter
    f = ArmFilter.load()                       # filter_fast.pkl: HGB fitted on train1000, tau chosen on val
    kept = f.filter_batch(arms_batch, raw_batch)   # arms_batch: list (per crop) of tracer arm dicts
                                                   # raw_batch: (B,18,H,W) Hydra logits (torch or numpy)

Features (per arm): tracer scalars (tip/base score, state confidence, step cost, length, steps, stop
reason), polyline geometry (straightness, turning, radial position of the ends), Hydra support /
centreline / direction agreement / tip & base heat sampled along the polyline, and overlap with the other
arms of the crop (one-sided mean distance to the nearest arm, to the nearest longer arm, counts of arms
within 4 px, identity distance).  All maps are sampled from logits (bilinear) and then activated.
"""
import pickle
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

HERE = Path(__file__).parent
STOPS = ["base", "loop", "bounds", "max_length", "max_steps", "lost"]
NAMES = (["tip_score", "base_score", "has_base", "state_conf", "step_cost", "length", "len_rel", "steps",
          "straightness", "turn_mean", "turn_max", "sup_mean", "sup_min", "sup_p10", "sup_frac", "cl_mean",
          "cl_p10", "cl_frac", "sup_base", "sup_tip", "cl_base", "cl_tip", "dir_cos_mean", "dir_cos_p10",
          "tip_heat_end", "base_heat_end", "r_base", "r_tip", "r_diff", "n_arms",
          "nn_one", "nn_one_rev", "nn_sym", "nn_len_ratio", "nn_idd", "nn_longer", "n_longer_close", "n_close",
          "nn_one_longer"] + [f"stop_{k}" for k in STOPS])
CH = [0, 1, 2, 3, 8, 9]  # support, centreline, dx, dy, base, tip
SPACING = 4.0


def _p10(x):
    return np.partition(x, len(x) // 10)[len(x) // 10]


def _resample(p, spacing=2.0):
    seg = np.sqrt(((p[1:] - p[:-1]) ** 2).sum(1))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    tot = cum[-1]
    if tot <= 1e-6:
        return p[:1].copy()
    d = np.arange(0.0, tot, spacing)
    if d[-1] < tot:
        d = np.append(d, tot)
    return np.stack([np.interp(d, cum, p[:, 0]), np.interp(d, cum, p[:, 1])], 1)


def _bilinear(maps, pts):
    """maps (C,H,W) float32; pts (N,2) xy -> (C,N), zero outside."""
    C, H, W = maps.shape
    x, y = pts[:, 0], pts[:, 1]
    x0 = np.floor(x).astype(np.int64); y0 = np.floor(y).astype(np.int64)
    fx = x - x0; fy = y - y0
    out = np.zeros((C, len(pts)), np.float32)
    for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = x0 + dx, y0 + dy
        ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        out[:, ok] += maps[:, yi[ok], xi[ok]] * w[ok]
    return out


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def crop_points(arms):
    P = [_resample(np.asarray(a["polyline"], np.float64), SPACING) for a in arms]
    return P, (np.concatenate(P) if P else np.zeros((0, 2)))


def crop_features(arms, raw, pts=None, S=None):
    """arms: tracer dicts of one crop; raw: (18,H,W) logits (numpy) or the 6 channels CH already sliced.
    Alternatively pass pts=crop_points(arms) and S=(6,Npts) logits already sampled at pts[1] (e.g. on GPU)."""
    n = len(arms)
    if n == 0:
        return np.zeros((0, len(NAMES)), np.float32)
    P, allp = pts if pts is not None else crop_points(arms)
    cnt = np.array([len(p) for p in P]); start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    if S is None:
        S = _bilinear(raw[CH] if raw.shape[0] == 18 else raw, allp)
    sup, cl = _sig(S[0]), _sig(S[1])
    fdx, fdy = np.tanh(S[2]), np.tanh(S[3])
    # pairwise one-sided mean distance
    D = cdist(allp, allp)
    colmin = np.minimum.reduceat(D, start, axis=1)               # (Npts, n): min over arm j's points
    one = np.add.reduceat(colmin, start, axis=0) / cnt[:, None]  # (n, n): mean over arm i's points
    np.fill_diagonal(one, np.inf)
    sym = 0.5 * (one + one.T)
    L = np.array([a["length_px"] for a in arms], float)
    ident = np.stack([np.asarray(a["identity"], float) for a in arms])
    idd = np.sqrt(((ident[:, None] - ident[None]) ** 2).sum(-1))
    med_len = np.median(L)
    cen = allp.mean(0)
    F = np.zeros((n, len(NAMES)), np.float32)
    for i, a in enumerate(arms):
        sl = slice(start[i], start[i] + cnt[i]); p = P[i]
        s, c = sup[sl], cl[sl]
        seg = np.diff(p, axis=0)
        sn = np.sqrt((seg ** 2).sum(1)) + 1e-9
        arc = sn.sum()
        chord = np.sqrt(((p[-1] - p[0]) ** 2).sum())
        if len(seg) > 1:
            t = seg / sn[:, None]
            turn = np.arccos(np.clip((t[1:] * t[:-1]).sum(1), -1, 1))
            # direction agreement at the points (field sampled at points, tangent from neighbours)
            tp = np.vstack([t[:1], 0.5 * (t[1:] + t[:-1]), t[-1:]])
        else:
            turn = np.zeros(1); tp = np.vstack([seg / sn[:, None]] * 2)[:len(p)]
        fx, fy = fdx[sl], fdy[sl]
        cosang = (tp[:, 0] * fx + tp[:, 1] * fy) / (np.sqrt(fx ** 2 + fy ** 2) + 1e-9)
        if n > 1:
            oi = one[i]; j1 = int(np.argmin(oi)); j2 = int(np.argmin(sym[i]))
            longer = L > L[i]
            f_dup = [oi[j1], one[j1, i], sym[i, j2], L[j1] / max(L[i], 1), idd[i, j1], float(L[j1] > L[i]),
                     float(((oi < 4) & longer).sum()), float((oi < 4).sum()),
                     float(oi[longer].min()) if longer.any() else 50.0]
        else:
            f_dup = [50.0, 50.0, 50.0, 0.0, 10.0, 0.0, 0.0, 0.0, 50.0]
        f_dup = [min(x, 50.0) for x in f_dup]
        rb = np.sqrt(((p[0] - cen) ** 2).sum()); rt = np.sqrt(((p[-1] - cen) ** 2).sum())
        k3 = min(3, len(s))
        F[i] = [a["tip_score"], a["base_score"], float(a["base_score"] > 0), a["state_confidence"],
                a["mean_step_cost"], L[i], L[i] / max(med_len, 1), a["steps"], chord / max(arc, 1e-6),
                turn.mean(), turn.max(), s.mean(), s.min(), _p10(s), (s > 0.5).mean(), c.mean(),
                _p10(c), (c > 0.3).mean(), s[:k3].mean(), s[-k3:].mean(), c[:k3].mean(),
                c[-k3:].mean(), cosang.mean(), _p10(cosang),
                _sig(S[5][start[i] + cnt[i] - 1]), _sig(S[4][start[i]]),
                rb, rt, rt - rb, n, *f_dup, *[float(a["stop_reason"] == k) for k in STOPS]]
    return F


class ArmFilter:
    def __init__(self, clf, tau):
        self.clf, self.tau = clf, tau

    @classmethod
    def load(cls, path=HERE / "filter_fast.pkl"):
        d = pickle.load(open(path, "rb"))
        return cls(d["clf"], d["tau"])

    def scores_batch(self, arms_batch, raw_batch):
        if hasattr(raw_batch, "is_cuda") and raw_batch.is_cuda:
            feats = self._features_gpu(arms_batch, raw_batch)
        else:
            raw_batch = raw_batch.detach().cpu().numpy() if hasattr(raw_batch, "detach") else raw_batch
            feats = [crop_features(a, np.asarray(r[CH] if r.shape[0] == 18 else r, np.float32))
                     for a, r in zip(arms_batch, raw_batch)]
        X = np.concatenate(feats) if feats else np.zeros((0, len(NAMES)))
        try:  # a single thread is much faster than an oversubscribed OpenMP pool for ~100 rows
            from threadpoolctl import threadpool_limits
            with threadpool_limits(1):
                p = self.clf.predict_proba(X)[:, 1] if len(X) else np.zeros(0)
        except ImportError:
            p = self.clf.predict_proba(X)[:, 1] if len(X) else np.zeros(0)
        out, k = [], 0
        for a in arms_batch:
            out.append(p[k:k + len(a)]); k += len(a)
        return out

    @staticmethod
    def _features_gpu(arms_batch, raw_batch):
        """Sample the 6 channels at all polyline points with one grid_sample on the GPU (no map copy)."""
        import torch
        import torch.nn.functional as Fnn
        pts = [crop_points(a) for a in arms_batch]
        B = len(arms_batch); H, W = raw_batch.shape[-2:]
        nmax = max([len(p[1]) for p in pts] + [1])
        g = np.zeros((B, 1, nmax, 2), np.float32)
        for b, (_, ap) in enumerate(pts):
            g[b, 0, :len(ap), 0] = ap[:, 0] / (W - 1) * 2 - 1
            g[b, 0, :len(ap), 1] = ap[:, 1] / (H - 1) * 2 - 1
        maps = raw_batch[:, CH] if raw_batch.shape[1] == 18 else raw_batch
        S = Fnn.grid_sample(maps.float(), torch.from_numpy(g).to(raw_batch.device), mode="bilinear",
                            padding_mode="zeros", align_corners=True)[:, :, 0].cpu().numpy()
        return [crop_features(a, None, pts=p, S=S[b, :, :len(p[1])]) for b, (a, p) in enumerate(zip(arms_batch, pts))]

    def filter_batch(self, arms_batch, raw_batch):
        return [[a for a, s in zip(arms, p) if s >= self.tau]
                for arms, p in zip(arms_batch, self.scores_batch(arms_batch, raw_batch))]
