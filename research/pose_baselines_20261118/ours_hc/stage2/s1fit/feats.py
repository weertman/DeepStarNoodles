"""Cheap per-arm and per-pair features for learned rescoring of traced arms.

arm_features(arms, raw) -> (n, F) float32, names in FEAT_NAMES
pair_features(arms)     -> dict of (n, n) matrices
raw: (18, H, W) Hydra logits (torch or numpy, CPU). Sampling uses nearest-pixel lookups along the
polyline only (no full-map activation), so cost is O(points)."""
import numpy as np, torch
from scipy.spatial.distance import cdist

STOPS = ["base", "lost", "bounds", "loop", "max_steps", "max_length", "invalid_seed"]

def _sig(x): return 1.0 / (1.0 + np.exp(-x))

def resample(poly, spacing):
    p = np.asarray(poly, float)
    if len(p) < 2: return p
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1); cum = np.r_[0, np.cumsum(seg)]
    if cum[-1] <= 0: return p[:1]
    s = np.linspace(0, cum[-1], max(2, int(np.ceil(cum[-1] / spacing)) + 1))
    return np.stack([np.interp(s, cum, p[:, 0]), np.interp(s, cum, p[:, 1])], 1)

def pair_mats(polys, ids):
    """All pairwise stats from ONE cdist over the crop's 4-px polyline vertices.
    ch: symmetric chamfer, ov: frac of shorter within 4 px of the other, sep: min separation,
    fon[i,j]: frac of i's vertices within 4 px of j, idd: identity distance."""
    n = len(polys)
    rs = [np.asarray(p, float).reshape(-1, 2) for p in polys]
    if n == 0:
        z = np.zeros((0, 0)); return z, z, z, z, rs, z
    cnt = np.array([len(p) for p in rs]); st = np.r_[0, np.cumsum(cnt)[:-1]]
    Pall = np.concatenate(rs); D = cdist(Pall, Pall)
    M = np.minimum.reduceat(D, st, axis=1)          # (Npts, n): min dist from each point to each arm
    mean_to = np.add.reduceat(M, st, axis=0) / cnt[:, None]   # (n, n): mean over i's pts of dist to arm j
    fon = np.add.reduceat((M <= 4.0).astype(float), st, axis=0) / cnt[:, None]
    sep = np.minimum.reduceat(M, st, axis=0)
    ch = 0.5 * (mean_to + mean_to.T)
    short_is_i = cnt[:, None] <= cnt[None, :]
    ov = np.where(short_is_i, fon, fon.T)
    np.fill_diagonal(ch, np.inf); np.fill_diagonal(sep, np.inf)
    idd = cdist(ids, ids)
    return ch, ov, sep, idd, rs, fon

FEAT_NAMES = None

def arm_features(arms, raw):
    global FEAT_NAMES
    n = len(arms)
    R = raw.numpy() if isinstance(raw, torch.Tensor) else raw
    H, W = R.shape[-2:]
    polys = [np.asarray(a["polyline"], float).reshape(-1, 2) for a in arms]
    ids = np.stack([np.asarray(a["identity"], float) for a in arms]) if n else np.zeros((0, 8))
    ch, ov, sep, idd, rs, FON = pair_mats(polys, ids)
    lens = np.array([a["length_px"] for a in arms], float)
    rows = []
    for i, a in enumerate(arms):
        p = resample(polys[i], 4.0)
        xi = np.clip(np.round(p[:, 0]).astype(int), 0, W - 1); yi = np.clip(np.round(p[:, 1]).astype(int), 0, H - 1)
        v = R[:18, yi, xi]  # (18, m) logits
        sup, cen, prog = _sig(v[0]), _sig(v[1]), _sig(v[4])
        dxy = np.tanh(v[2:4])  # direction field
        tang = np.gradient(p, axis=0); tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-6
        dn = dxy / (np.linalg.norm(dxy, axis=0, keepdims=True) + 1e-6)
        align = (dn.T * tang).sum(1)
        emb = v[10:18].T
        ed = np.linalg.norm(emb - ids[i][None], axis=1)
        m = len(p); k = max(1, m // 5)
        b0, t0 = p[0], p[-1]
        bx, by = int(np.clip(round(b0[0]), 0, W - 1)), int(np.clip(round(b0[1]), 0, H - 1))
        tx, ty = int(np.clip(round(t0[0]), 0, W - 1)), int(np.clip(round(t0[1]), 0, H - 1))
        def win(c, x, y, r=4):
            return float(_sig(R[c, max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].max()))
        # progress monotonicity
        pc = np.corrcoef(np.arange(m), prog)[0, 1] if m > 2 and prog.std() > 1e-6 else 0.0
        # context
        others = [j for j in range(n) if j != i]
        if others:
            chi = ch[i, others]; jn = others[int(np.argmin(chi))]
            fon = FON[i, jn]; fon_rev = FON[jn, i]
            ctx = [chi.min(), ov[i, jn], fon, fon_rev, idd[i, jn], lens[i] / max(lens[jn], 1e-3), sep[i, others].min(),
                   float((ch[i, others] < 8).sum()), float((ov[i, others] > 0.5).sum()),
                   float(np.linalg.norm(b0 - np.asarray(polys[jn])[0])), float(np.linalg.norm(t0 - np.asarray(polys[jn])[-1])),
                   float(arms[jn]["base_score"] > 0), arms[jn]["tip_score"]]
        else:
            ctx = [99, 0, 0, 0, 9, 9, 99, 0, 0, 99, 99, 0, 0]
        # centroid of all arms' bases as disc proxy
        bases = np.array([pp[0] for pp in polys])
        disc = np.median(bases, axis=0)
        r_base = np.linalg.norm(b0 - disc); r_tip = np.linalg.norm(t0 - disc)
        sr = a["stop_reason"]
        f = [a["tip_score"], a["base_score"], float(a["base_score"] > 0), a["length_px"], a["steps"], a["state_confidence"],
             a["length_px"] / max(a["steps"], 1),
             *[float(sr == s) for s in STOPS[:5]],
             sup.mean(), sup.min(), np.percentile(sup, 10), (sup > 0.5).mean(),
             cen.mean(), cen.min(), np.percentile(cen, 10),
             align.mean(), np.percentile(align, 10), np.abs(align).mean(),
             prog[:k].mean(), prog[-k:].mean(), prog[-k:].mean() - prog[:k].mean(), pc,
             ed.mean(), ed.max(), np.percentile(ed, 90),
             win(8, bx, by), win(9, tx, ty), win(9, bx, by), win(8, tx, ty), win(5, bx, by), win(0, bx, by, 1), win(0, tx, ty, 1),
             r_base, r_tip, r_tip - r_base, float(min(t0[0], t0[1], W - 1 - t0[0], H - 1 - t0[1])),
             float(n), a["length_px"] / max(np.median(lens), 1e-3), float((lens > lens[i]).sum()) / max(n, 1),
             *ctx]
        rows.append(f)
    if FEAT_NAMES is None:
        FEAT_NAMES = (["tip_score", "base_score", "has_base", "length", "steps", "state_conf", "step_len"]
                      + [f"stop_{s}" for s in STOPS[:5]]
                      + ["sup_mean", "sup_min", "sup_p10", "sup_frac", "cen_mean", "cen_min", "cen_p10",
                         "align_mean", "align_p10", "align_abs", "prog_base", "prog_tip", "prog_rise", "prog_corr",
                         "emb_mean", "emb_max", "emb_p90", "basemap_at_base", "tipmap_at_tip", "tipmap_at_base", "basemap_at_tip",
                         "mouth_at_base", "sup_at_base", "sup_at_tip", "r_base", "r_tip", "r_rise", "tip_border",
                         "n_arms", "len_rel", "len_rank",
                         "nn_chamfer", "nn_overlap", "nn_frac_on", "nn_frac_rev", "nn_iddist", "nn_lenratio", "min_sep",
                         "n_close8", "n_ov50", "nn_base_d", "nn_tip_d", "nn_has_base", "nn_tip_score"])
    X = np.asarray(rows, np.float32).reshape(n, -1)
    return X, dict(ch=ch, ov=ov, sep=sep, idd=idd, fon=FON)

def gt_cost(arms, gt):
    """(n_arms, n_gt) scorer chamfer cost."""
    if not arms or not gt: return np.zeros((len(arms), len(gt)))
    C = np.zeros((len(arms), len(gt)))
    for i, a in enumerate(arms):
        from hc import _resample_polyline
        dd = _resample_polyline(np.asarray(a["polyline"], float), spacing=2.0)
        for j, g in enumerate(gt):
            D = cdist(dd, g); C[i, j] = 0.5 * (D.min(1).mean() + D.min(0).mean())
    return C

def greedy_match(C, tol):
    """scorer greedy one-to-one; returns matched gt index per arm (-1 = FP)."""
    m = -np.ones(C.shape[0], int)
    if C.size == 0: return m
    order = np.argsort(C, axis=None, kind="stable")
    ug = set()
    for f in order:
        i, j = divmod(int(f), C.shape[1])
        if C[i, j] > tol: break
        if m[i] >= 0 or j in ug: continue
        m[i] = j; ug.add(j)
    return m


# ---------------------------------------------------------------- vectorised deployment version
FAST_NAMES = ["tip_score", "base_score", "has_base", "length", "steps", "state_conf", "step_len",
              "p0_invalid", "p0_continue", "p0_base", "cont_mean", "cont_min", "lost_max",
              "sup_mean", "sup_min", "cen_mean", "cen_min", "align_mean", "align_min", "prog_base", "prog_tip",
              "emb_mean", "emb_max", "basemap_at_base", "tipmap_at_tip", "tipmap_at_base", "sup_at_tip",
              "r_base", "r_tip", "tip_border", "n_arms", "len_rel", "len_rank",
              "nn_chamfer", "nn_overlap", "nn_frac_on", "nn_frac_rev", "nn_iddist", "nn_lenratio", "min_sep",
              "n_close8", "nn_base_d", "nn_has_base", "nn_tip_score"]

def arm_features_fast(arms, raw):
    """Same information as arm_features (subset + GRU stats), vectorised over all arm vertices of a crop.
    raw: (18,H,W) logits as numpy (or torch CPU). Returns (n, len(FAST_NAMES)) float32 and pair dict."""
    n = len(arms)
    if n == 0: return np.zeros((0, len(FAST_NAMES)), np.float32), {}
    R = raw.numpy() if isinstance(raw, torch.Tensor) else raw
    H, W = R.shape[-2:]
    polys = [np.asarray(a["polyline"], np.float64).reshape(-1, 2) for a in arms]
    ids = np.stack([np.asarray(a["identity"], np.float64) for a in arms])
    cnt = np.array([len(p) for p in polys]); st = np.r_[0, np.cumsum(cnt)[:-1]]; en = st + cnt - 1
    Pall = np.concatenate(polys)
    xi = np.clip(np.rint(Pall[:, 0]).astype(np.intp), 0, W - 1); yi = np.clip(np.rint(Pall[:, 1]).astype(np.intp), 0, H - 1)
    V = R[:18, yi, xi].astype(np.float64)                          # (18, N)
    sup, cen, prog = _sig(V[0]), _sig(V[1]), _sig(V[4])
    # tangent by central differences within each arm
    nxt = np.minimum(np.arange(len(Pall)) + 1, np.repeat(en, cnt)); prv = np.maximum(np.arange(len(Pall)) - 1, np.repeat(st, cnt))
    tang = Pall[nxt] - Pall[prv]; tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-6
    d = np.tanh(V[2:4]).T; d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
    align = (d * tang).sum(1)
    owner = np.repeat(np.arange(n), cnt)
    ed = np.linalg.norm(V[10:18].T - ids[owner], axis=1)
    mean = lambda v: np.add.reduceat(v, st) / cnt
    mn = lambda v: np.minimum.reduceat(v, st)
    # endpoint values: base = first vertex, tip = last vertex (3x3 windows via max over 9 offsets)
    def win(c, idx, r=2):
        o = np.array([-r, 0, r])
        yy = np.clip(yi[idx][:, None, None] + o[None, :, None], 0, H - 1)
        xx = np.clip(xi[idx][:, None, None] + o[None, None, :], 0, W - 1)
        return _sig(R[c][yy, xx].reshape(len(idx), -1).max(1))
    sec = np.minimum(st + 1, en); pen = np.maximum(en - 1, st)
    b0, t0 = Pall[st], Pall[en]
    disc = np.median(b0, axis=0); r_base = np.linalg.norm(b0 - disc, axis=1); r_tip = np.linalg.norm(t0 - disc, axis=1)
    lens = np.array([a["length_px"] for a in arms], float)
    # pairs from one cdist
    D = cdist(Pall, Pall); M = np.minimum.reduceat(D, st, axis=1)
    mean_to = np.add.reduceat(M, st, axis=0) / cnt[:, None]
    fon = np.add.reduceat((M <= 4.0).astype(float), st, axis=0) / cnt[:, None]
    sep = np.minimum.reduceat(M, st, axis=0); ch = 0.5 * (mean_to + mean_to.T)
    ov = np.where(cnt[:, None] <= cnt[None, :], fon, fon.T)
    np.fill_diagonal(ch, np.inf); np.fill_diagonal(sep, np.inf)
    idd = cdist(ids, ids)
    if n > 1:
        jn = np.argmin(ch, axis=1); ar = np.arange(n)
        has_b = np.array([a["base_score"] > 0 for a in arms], float); tsc = np.array([a["tip_score"] for a in arms])
        ctx = np.stack([ch[ar, jn], ov[ar, jn], fon[ar, jn], fon[jn, ar], idd[ar, jn], lens / np.maximum(lens[jn], 1e-3),
                        sep.min(1), (ch < 8).sum(1), np.linalg.norm(b0 - b0[jn], axis=1), has_b[jn], tsc[jn]], 1)
    else:
        ctx = np.array([[99, 0, 0, 0, 9, 9, 99, 0, 99, 0, 0]], float)
    g = lambda k, dflt=0.0: np.array([float(a.get(k, dflt)) for a in arms])
    X = np.column_stack([
        g("tip_score"), g("base_score"), (g("base_score") > 0).astype(float), lens, g("steps"), g("state_confidence"),
        lens / np.maximum(g("steps"), 1),
        g("p0_invalid"), g("p0_continue"), g("p0_base"), g("cont_mean"), g("cont_min"), g("lost_max"),
        mean(sup), mn(sup), mean(cen), mn(cen), mean(align), mn(align),
        0.5 * (prog[st] + prog[sec]), 0.5 * (prog[en] + prog[pen]),
        mean(ed), np.maximum.reduceat(ed, st),
        win(8, st), win(9, en), win(9, st), win(0, en, 1),
        r_base, r_tip, np.minimum(np.minimum(t0[:, 0], t0[:, 1]), np.minimum(W - 1 - t0[:, 0], H - 1 - t0[:, 1])),
        np.full(n, float(n)), lens / max(np.median(lens), 1e-3), (lens[None, :] > lens[:, None]).sum(1) / n,
        ctx])
    return X.astype(np.float32), dict(ch=ch, ov=ov, sep=sep, idd=idd, fon=fon)
