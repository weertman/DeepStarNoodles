"""End-point corrector for traced arms (bases lens, 2026-11-20).

Post-processing applied to the tracer's output arms (after its built-in duplicate suppression).
For each arm and each end (base, tip) it samples the raw Hydra logits on a 15x9 grid in the end's
local frame (t = unit vector from the end 8 px into the arm, n = normal; along -16..+12 px, lateral -8..+8 px,
2-px spacing), adds 12 scalars (arm length, #points, steps, tip/base score, state confidence, crop arm count,
radial position of the end relative to the centroid of all arm bases), and predicts the annotated end's
offset (s along t, n lateral) with four HistGradientBoosting regressors fitted on train1000 only
(fit_endfix.py -> endfix_models.pkl).  The arm is then trimmed (s>0) or extended straight (s<0) at that end
and the end is shifted laterally by n, fading linearly to 0 over `blend` px along the arm.

    import endfix; fix = endfix.EndFix.load()          # endfix_models.pkl next to this file
    arms = hc.trace(cache, tracer, params)
    arms[uid] = fix(raw_logits[uid], arms[uid])           # raw: [>=10,H,W] tensor/ndarray; returns new arm dicts
"""
from pathlib import Path
import pickle, contextlib, numpy as np, torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

SS = np.arange(-16, 13, 2.0); NN = np.arange(-8, 9, 2.0)
GS, GN = [g.ravel() for g in np.meshgrid(SS, NN, indexing="ij")]
NCH = 10

def _frame(d, k_px=8.0):
    seg = np.linalg.norm(np.diff(d, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)])
    k = min(int(np.searchsorted(cum, k_px)), len(d) - 1)
    t = d[k] - d[0]; t = t / (np.linalg.norm(t) + 1e-9)
    return t, np.array([-t[1], t[0]]), cum

def features(raw, arms, end, smp=None):
    """Vectorised version of basefix.arm_features (same feature layout).  raw: [>=10,H,W] logits.
    smp: optional pre-sampled [A,C,G] grid values (from features_batch)."""
    if smp is None: raw = torch.as_tensor(raw)[:NCH].float()
    polys = [np.asarray(a["polyline"], np.float64)[::(1 if end == "base" else -1)] for a in arms]
    if not polys: return np.zeros((0, NCH * len(GS) + 12), np.float32), []
    ends = np.array([p[0] for p in polys])
    # NB: features were fitted with the centroid of the *end* points of the same end (basefix used p[0] of the
    # oriented polylines); keep that convention.
    cen = ends.mean(0); radii = np.linalg.norm(ends - cen, axis=1); medr = np.median(radii)
    frames = [_frame(d) for d in polys]
    if smp is not None:
        return _assemble(arms, polys, frames, smp, cen, radii, medr), frames
    pts = _grid_pts(polys, frames)
    H, W = raw.shape[-2:]
    g = torch.as_tensor(pts, dtype=torch.float32, device=raw.device)
    # map_coordinates(order=1, mode='nearest') == grid_sample(bilinear, border, align_corners=True)
    gx = 2 * g[..., 0] / (W - 1) - 1; gy = 2 * g[..., 1] / (H - 1) - 1
    smp = F.grid_sample(raw[None], torch.stack([gx, gy], -1).reshape(1, -1, 1, 2), mode="bilinear",
                        padding_mode="border", align_corners=True)[0, :, :, 0].reshape(NCH, len(polys), -1).cpu().numpy()
    smp = smp.transpose(1, 0, 2).copy()  # [A,C,G]
    return _assemble(arms, polys, frames, smp, cen, radii, medr), frames

def _grid_pts(polys, frames):
    return np.stack([d[0] + GS[:, None] * t + GN[:, None] * n for d, (t, n, _) in zip(polys, frames)])  # [A,G,2]

def _assemble(arms, polys, frames, smp, cen, radii, medr):
    X = []
    for k, (a, d, (t, n, cum)) in enumerate(zip(arms, polys, frames)):
        s = smp[k]; tx, ty = np.tanh(s[2]), np.tanh(s[3])
        s[2] = tx * t[0] + ty * t[1]; s[3] = tx * n[0] + ty * n[1]
        rad = d[0] - cen; rn = np.linalg.norm(rad) + 1e-9
        sc = [cum[-1], len(d), a.get("steps", 0), a.get("tip_score", 0), a.get("base_score", 0), a.get("state_confidence", 0),
              len(arms), radii[k], radii[k] - medr, medr, float(np.dot(rad / rn, -t)), float(np.dot(rad / rn, n))]
        X.append(np.concatenate([s.ravel(), sc]))
    return np.asarray(X, np.float32)

def features_batch(raw, arms_list, end):
    """features() for every crop of a batch with ONE grid_sample. raw: (B,>=10,H,W) tensor."""
    B = len(arms_list); H, W = raw.shape[-2:]
    pre = []
    for arms in arms_list:
        polys = [np.asarray(a["polyline"], np.float64)[::(1 if end == "base" else -1)] for a in arms]
        frames = [_frame(d) for d in polys]
        pre.append((polys, frames, _grid_pts(polys, frames).reshape(-1, 2) if polys else np.zeros((0, 2))))
    nmax = max([len(p[2]) for p in pre] + [1])
    g = np.zeros((B, nmax, 1, 2), np.float32)
    for b, (_, _, pts) in enumerate(pre):    # float32 arithmetic, as in features()
        p32 = pts.astype(np.float32)
        g[b, :len(pts), 0, 0] = 2 * p32[:, 0] / (W - 1) - 1; g[b, :len(pts), 0, 1] = 2 * p32[:, 1] / (H - 1) - 1
    S = F.grid_sample(raw[:, :NCH].float(), torch.as_tensor(g, device=raw.device), mode="bilinear",
                      padding_mode="border", align_corners=True)[..., 0].cpu().numpy()      # (B,C,nmax)
    out = []
    for b, arms in enumerate(arms_list):
        if not arms: out.append(None); continue
        A = len(arms); smp = S[b, :, :A * len(GS)].reshape(NCH, A, -1).transpose(1, 0, 2).copy()
        polys, frames, _ = pre[b]
        ends = np.array([q[0] for q in polys]); cen = ends.mean(0); radii = np.linalg.norm(ends - cen, axis=1)
        out.append(_assemble(arms, polys, frames, smp, cen, radii, np.median(radii)))
    return out

def grid_samples_batch(raw, arms_list, end):
    """stage2: the per-arm [A,C,G] grid samples of features_batch (they do not depend on the other arms of the
    crop), so EndFix features of any later-selected subset can be assembled exactly without the maps."""
    B = len(arms_list); H, W = raw.shape[-2:]
    pre = []
    for arms in arms_list:
        polys = [np.asarray(a["polyline"], np.float64)[::(1 if end == "base" else -1)] for a in arms]
        frames = [_frame(d) for d in polys]
        pre.append(_grid_pts(polys, frames).reshape(-1, 2) if polys else np.zeros((0, 2)))
    nmax = max([len(p) for p in pre] + [1])
    g = np.zeros((B, nmax, 1, 2), np.float32)
    for b, pts in enumerate(pre):
        p32 = pts.astype(np.float32)
        g[b, :len(pts), 0, 0] = 2 * p32[:, 0] / (W - 1) - 1; g[b, :len(pts), 0, 1] = 2 * p32[:, 1] / (H - 1) - 1
    S = F.grid_sample(raw[:, :NCH].float(), torch.as_tensor(g, device=raw.device), mode="bilinear",
                      padding_mode="border", align_corners=True)[..., 0].cpu().numpy()
    return [S[b, :, :len(a) * len(GS)].reshape(NCH, len(a), -1).transpose(1, 0, 2).copy() if a else None
            for b, a in enumerate(arms_list)]

def features_from_samples(arms, smp, end):
    """stage2: features_batch() for one crop's (sub)set of arms from their stored [A,C,G] samples."""
    polys = [np.asarray(a["polyline"], np.float64)[::(1 if end == "base" else -1)] for a in arms]
    frames = [_frame(d) for d in polys]
    ends = np.array([q[0] for q in polys]); cen = ends.mean(0); radii = np.linalg.norm(ends - cen, axis=1)
    return _assemble(arms, polys, frames, smp.copy(), cen, radii, np.median(radii))

def move_end(d, s, nlat=0.0, blend=20.0):
    """d oriented with the end to move first.  s>0 trims s px, s<0 extends straight by -s px; lateral nlat fades over blend px."""
    d = np.asarray(d, np.float64); t, n, cum = _frame(d)
    if s < 0:
        d = np.vstack([d[0] + t * s, d]); cum = np.concatenate([[0], cum - s])
    elif s > 0:
        if cum[-1] - s < 8: return d
        j = max(int(np.searchsorted(cum, s)), 1)
        tt = (s - cum[j - 1]) / max(cum[j] - cum[j - 1], 1e-9); q = d[j - 1] + tt * (d[j] - d[j - 1])
        d = np.vstack([q, d[j:]]); cum = np.concatenate([[0], cum[j:] - s])
    if nlat:
        d = d + (nlat * np.clip(1 - cum / blend, 0, 1))[:, None] * n[None]
    return d

class EndFix:
    def __init__(self, models, blend=20.0, w=(1.0, 1.0, 1.0, 1.0), limit_threads=True):
        self.m, self.blend, self.w, self.limit_threads = models, blend, w, limit_threads   # models[(end, 0|1)], w = (base_s, base_n, tip_s, tip_n)
    @classmethod
    def load(cls, path=Path(__file__).parent / "endfix_models.pkl", **kw):
        return cls(pickle.load(open(path, "rb")), **kw)
    def predict(self, raw, arms):
        out = {}
        for e in ("base", "tip"):
            X, _ = features(raw, arms, e)
            # single-threaded predict: OpenMP start-up on these tiny batches costs ~100x more than the trees
            with threadpool_limits(limits=1, user_api="openmp"):
                for k in (0, 1): out[(e, k)] = self.m[(e, k)].predict(X) if len(X) else np.zeros(0)
        return out
    def __call__(self, raw, arms):
        if not arms: return arms
        p = self.predict(raw, arms); wb_s, wb_n, wt_s, wt_n = self.w; new = []
        for i, a in enumerate(arms):
            d = move_end(a["polyline"], wb_s * p[("base", 0)][i], wb_n * p[("base", 1)][i], self.blend)
            d = move_end(d[::-1], wt_s * p[("tip", 0)][i], wt_n * p[("tip", 1)][i], self.blend)[::-1]
            b = dict(a); b["polyline"] = d.astype(np.float32); new.append(b)
        return new

    def apply_feats(self, arms_list, feats):
        """stage2: EndFix.batch from precomputed features {end: per-crop X or None}."""
        idx = [i for i, a in enumerate(arms_list) if a]
        if not idx: return arms_list
        p = {}
        with (threadpool_limits(limits=1, user_api="openmp") if self.limit_threads else contextlib.nullcontext()):
            for e in ("base", "tip"):
                X = np.concatenate([feats[e][i] for i in idx])
                for k in (0, 1): p[(e, k)] = self.m[(e, k)].predict(X)
        out, o = [list(a) for a in arms_list], 0
        wb_s, wb_n, wt_s, wt_n = self.w
        for i in idx:
            new = []
            for a in arms_list[i]:
                d = move_end(a["polyline"], wb_s * p[("base", 0)][o], wb_n * p[("base", 1)][o], self.blend)
                d = move_end(d[::-1], wt_s * p[("tip", 0)][o], wt_n * p[("tip", 1)][o], self.blend)[::-1]
                b = dict(a); b["polyline"] = d.astype(np.float32); new.append(b); o += 1
            out[i] = new
        return out

    def batch(self, raws, arms_list):
        """Same result as [self(r, a) for r, a in zip(raws, arms_list)] with one predict call per regressor."""
        if torch.is_tensor(raws) and raws.dim() == 4:      # batched path: one grid_sample per end
            feats = {e: features_batch(raws, arms_list, e) for e in ("base", "tip")}
        else:
            feats = {e: [features(r, a, e)[0] if a else None for r, a in zip(raws, arms_list)] for e in ("base", "tip")}
        idx = [i for i, a in enumerate(arms_list) if a]
        if not idx: return arms_list
        p = {}
        with (threadpool_limits(limits=1, user_api="openmp") if self.limit_threads else contextlib.nullcontext()):
            for e in ("base", "tip"):
                X = np.concatenate([feats[e][i] for i in idx])
                for k in (0, 1): p[(e, k)] = self.m[(e, k)].predict(X)
        out, o = [list(a) for a in arms_list], 0
        wb_s, wb_n, wt_s, wt_n = self.w
        for i in idx:
            new = []
            for a in arms_list[i]:
                d = move_end(a["polyline"], wb_s * p[("base", 0)][o], wb_n * p[("base", 1)][o], self.blend)
                d = move_end(d[::-1], wt_s * p[("tip", 0)][o], wt_n * p[("tip", 1)][o], self.blend)[::-1]
                b = dict(a); b["polyline"] = d.astype(np.float32); new.append(b); o += 1
            out[i] = new
        return out
