"""Late-fusion library: pooled candidate features, labels, models, greedy pair-duplicate NMS, merging.

Pooled candidate index per crop: ours (stage-1 WIDE trace) 0..n_o-1, then YOLO (raw conf >= 0.05) n_o..n_o+n_y-1.
"""
import sys, pickle, json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
HERE = Path(__file__).resolve().parent
S1 = Path("$CAMPAIGN/ours_hc/stage1")
sys.path.insert(0, str(S1)); sys.path.insert(0, str(S1.parent))
import hc, ev
from s1dec import feats

M1 = pickle.load(open(S1 / "s1dec/final_arm.pkl", "rb"))
COLS38 = M1["cols"]
ARM_HP = dict(learning_rate=0.03, max_iter=300, max_leaf_nodes=8, min_samples_leaf=40, l2_regularization=1.0, random_state=0)
PAIR_HP = dict(learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=40, random_state=0)
nnz = lambda x: np.nan_to_num(x, nan=0, posinf=99, neginf=-99)

def load(split):
    T = pickle.load(open(HERE / f"tab_{split}.pkl", "rb"))
    rows = hc.rows(split)
    for r in rows:
        c = T["crops"][r["uid"]]; c["group"] = r["split_group_id"]; c["ngt"] = len(r["arms_gt"])
    T["uids"] = [r["uid"] for r in rows]
    return T

def colidx(names, cols): return [names.index(c) for c in cols]

# ------------------------------------------------------------------ stage-1 out-of-fold arm score on train1000
def oof_s1(T, k=5):
    """Refit the stage-1 rescorer arm models (same recipe: 38 cols, non-unique 8-px and 4-px labels, mean of the two)
    in grouped k-fold on train1000 -> out-of-fold s1 for every ours candidate (replaces the in-sample score)."""
    ci = colidx(T["names"], COLS38); U = T["uids"]; C = T["crops"]
    X = np.concatenate([C[u]["X_o"][:, ci] for u in U]); own = np.concatenate([[i] * C[u]["n_o"] for i, u in enumerate(U)]).astype(int)
    mc = np.concatenate([C[u]["C"][:C[u]["n_o"]].min(1) if C[u]["ngt"] and C[u]["n_o"] else np.full(C[u]["n_o"], 99.) for u in U])
    g = np.array([C[U[i]]["group"] for i in own])
    s = np.zeros(len(X))
    for tr, te in GroupKFold(k).split(X, groups=g):
        p = 0
        for tol in (8, 4):
            m = HistGradientBoostingClassifier(**ARM_HP).fit(nnz(X[tr]), (mc[tr] <= tol).astype(int))
            p = p + 0.5 * m.predict_proba(nnz(X[te]))[:, 1]
        s[te] = p
    o = 0
    for u in U:
        n = C[u]["n_o"]; C[u]["s1_oof"] = s[o:o + n]; o += n

# ------------------------------------------------------------------ geometry helpers
def r4(p):
    p = np.asarray(p, np.float64)
    return feats.resample(p, 4.0) if len(p) >= 2 else p

def pair_stats(polys):
    """Pairwise stats over 4-px vertex sets: ch (symmetric chamfer), fon[i,j] (frac of i within 4 px of j), sep."""
    n = len(polys)
    if n == 0: z = np.zeros((0, 0)); return z, z, z
    rs = [r4(p) for p in polys]; cnt = np.array([len(p) for p in rs]); st = np.r_[0, np.cumsum(cnt)[:-1]]
    D = cdist(np.concatenate(rs), np.concatenate(rs)); M = np.minimum.reduceat(D, st, axis=1)
    mean_to = np.add.reduceat(M, st, axis=0) / cnt[:, None]
    fon = np.add.reduceat((M <= 4.0).astype(float), st, axis=0) / cnt[:, None]
    sep = np.minimum.reduceat(M, st, axis=0); ch = 0.5 * (mean_to + mean_to.T)
    np.fill_diagonal(ch, np.inf); np.fill_diagonal(sep, np.inf)
    return ch, fon, sep

ARM_EXTRA = ["src", "s1", "y_conf", "y_rel", "y_rank", "y_keep", "kc_mean", "kc_min", "kc_base", "kc_tip",
             "x_ch", "x_fon", "x_fon_rev", "x_q", "x_ch_strong", "x_n8", "x_lr", "x_idd"]
CROSS = ["x_ch", "x_fon", "x_fon_rev", "x_q", "x_ch_strong", "x_n8", "x_lr", "x_idd"]
PAIR_NAMES = ["ch", "ov", "fon_ij", "fon_ji", "idd", "sep", "lratio", "base_d", "tip_d", "len_min", "ptype",
              "s1_min", "s1_max", "yc_min", "yc_max", "tsc_min", "tsc_max", "hb_sum"]

def crop_tables(c, s1key="s1"):
    """Per-crop pooled arm feature matrix (X38 + ARM_EXTRA), pair index/features, cost matrix, polylines."""
    no, ny = c["n_o"], c["n_y"]; n = no + ny
    polys = c["poly_o"] + c["poly_y"]
    src = np.r_[np.zeros(no), np.ones(ny)]
    s1 = np.r_[c[s1key], np.full(ny, np.nan)]
    yc = np.r_[np.full(no, np.nan), c["y_score"]]
    yrel = np.r_[np.full(no, np.nan), c["y_score"] / max(c["y_score"].max(), 1e-3) if ny else np.zeros(0)]
    yrank = np.r_[np.full(no, np.nan), np.argsort(np.argsort(-c["y_score"])) if ny else np.zeros(0)]
    ykeep = np.r_[np.full(no, np.nan), c["y_base_keep"].astype(float)]
    kc = c["y_kconf"].reshape(ny, -1)
    kcs = [np.r_[np.full(no, np.nan), f(kc) if ny else np.zeros(0)] for f in
           (lambda k: k.mean(1), lambda k: k.min(1), lambda k: k[:, 0], lambda k: k[:, -1])]
    ids = np.concatenate([c["id_o"], c["id_y"]]) if n else np.zeros((0, 8))
    ch, fon, sep = pair_stats(polys)
    L = np.array([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in polys]) if n else np.zeros(0)
    q = np.where(src == 0, s1, yc)                                   # source's own confidence
    strong = np.where(src == 0, np.nan_to_num(s1) >= 0.65, np.nan_to_num(ykeep) > 0)
    cross = np.full((n, len(CROSS)), np.nan)
    for i in range(n):
        O = np.nonzero(src != src[i])[0]
        if not len(O): continue
        j = O[np.argmin(ch[i, O])]
        S = O[strong[O]]
        cross[i] = [ch[i, j], fon[i, j], fon[j, i], q[j], ch[i, S].min() if len(S) else np.nan,
                    float((ch[i, O] < 8).sum()), L[i] / max(L[j], 1e-3), np.linalg.norm(ids[i] - ids[j])]
    X38 = np.concatenate([c["X_o"], c["X_y"]]) if n else np.zeros((0, len(feats.FAST_NAMES)))
    X = np.column_stack([X38, src, s1, yc, yrel, yrank, ykeep, *kcs, cross]) if n else np.zeros((0, X38.shape[1] + len(ARM_EXTRA)))
    # pairs
    if n > 1:
        ov = np.where(np.array([len(r4(p)) for p in polys])[:, None] <= np.array([len(r4(p)) for p in polys])[None, :], fon, fon.T)
        I, J = np.nonzero(np.triu(ch < 25.0, 1) | np.triu(ov > 0.2, 1))
        b = np.array([p[0] for p in polys]); t = np.array([p[-1] for p in polys])
        tsc = np.r_[[a["tip_score"] for a in c["arms_o"]], np.full(ny, np.nan)]
        hb = np.r_[[float(a["base_score"] > 0) for a in c["arms_o"]], np.full(ny, np.nan)]
        mn = lambda v: np.fmin(v[I], v[J]); mx = lambda v: np.fmax(v[I], v[J])
        PF = np.column_stack([ch[I, J], ov[I, J], fon[I, J], fon[J, I], np.linalg.norm(ids[I] - ids[J], axis=1), sep[I, J],
                              np.minimum(L[I], L[J]) / np.maximum(np.maximum(L[I], L[J]), 1e-3),
                              np.linalg.norm(b[I] - b[J], axis=1), np.linalg.norm(t[I] - t[J], axis=1), np.minimum(L[I], L[J]),
                              src[I] + src[J], mn(s1), mx(s1), mn(yc), mx(yc), mn(tsc), mx(tsc), np.nan_to_num(hb[I]) + np.nan_to_num(hb[J])])
        ij = np.stack([I, J], 1)
    else:
        ij, PF = np.zeros((0, 2), int), np.zeros((0, len(PAIR_NAMES)))
    return dict(X=X, src=src, ij=ij, PF=PF, ch=ch, fon=fon, polys=polys, n=n, no=no, ny=ny)

def build_all(T, s1key):
    out = {}
    for u in T["uids"]:
        c = T["crops"][u]; t = crop_tables(c, s1key); t["C"] = c["C"]; t["ngt"] = c["ngt"]; out[u] = t
    return out

def arm_names(T): return list(T["names"]) + ARM_EXTRA

# ------------------------------------------------------------------ models
def fit_models(tabs, cols, srcs=(0, 1), pair_types=(0, 1, 2), arm_hp=ARM_HP):
    X, y8, y4 = [], [], []
    for t in tabs.values():
        if not t["n"]: continue
        m = np.isin(t["src"], srcs)
        mc = t["C"].min(1) if t["ngt"] else np.full(t["n"], 99.)
        X.append(t["X"][m][:, cols]); y8.append(mc[m] <= 8); y4.append(mc[m] <= 4)
    X = nnz(np.concatenate(X)); y8 = np.concatenate(y8).astype(int); y4 = np.concatenate(y4).astype(int)
    arm = [HistGradientBoostingClassifier(**arm_hp).fit(X, y8), HistGradientBoostingClassifier(**arm_hp).fit(X, y4)]
    PX, PY = [], []
    for t in tabs.values():
        if not len(t["ij"]) or not t["ngt"]: continue
        I, J = t["ij"].T; m = np.isin(t["src"][I], srcs) & np.isin(t["src"][J], srcs) & np.isin(t["PF"][:, 10], pair_types)
        g = t["C"].argmin(1); mc = t["C"].min(1); ok = m & (mc[I] <= 12) & (mc[J] <= 12)
        PX.append(t["PF"][ok]); PY.append((g[I[ok]] == g[J[ok]]).astype(int))
    pair = HistGradientBoostingClassifier(**PAIR_HP).fit(nnz(np.concatenate(PX)), np.concatenate(PY))
    return dict(arm=arm, pair=pair, cols=cols, srcs=srcs, n_arm=len(X), pos8=float(y8.mean()), n_pair=int(sum(map(len, PY))))

def apply_models(tabs, M):
    for t in tabs.values():
        n = t["n"]; t["s"] = np.full(n, -1.0); t["D"] = np.zeros((n, n))
        if not n: continue
        m = np.isin(t["src"], M["srcs"])
        if m.any():
            Xm = nnz(t["X"][m][:, M["cols"]])
            t["s"][m] = 0.5 * M["arm"][0].predict_proba(Xm)[:, 1] + 0.5 * M["arm"][1].predict_proba(Xm)[:, 1]
        if len(t["ij"]):
            d = M["pair"].predict_proba(nnz(t["PF"]))[:, 1]; I, J = t["ij"].T
            t["D"][I, J] = d; t["D"][J, I] = d

def greedy(s, D, thr, dup):
    keep = np.zeros(len(s), bool)
    for i in np.argsort(-s, kind="stable"):
        if s[i] < thr: break
        k = np.nonzero(keep)[0]
        if len(k) and D[i, k].max() > dup: continue
        keep[i] = True
    return keep

def select(tabs, thr, dup, skey="s", Dkey="D"):
    return {u: greedy(t[skey], t[Dkey], thr, dup) if t["n"] else np.zeros(0, bool) for u, t in tabs.items()}

def greedy_ps(t, to, ty, dup):
    """greedy NMS in fused-score order with per-source thresholds (ours: to, YOLO: ty)."""
    thr = np.where(t["src"] == 0, to, ty); keep = np.zeros(t["n"], bool)
    for i in np.argsort(-t["s"], kind="stable"):
        if t["s"][i] < thr[i]: continue
        k = np.nonzero(keep)[0]
        if len(k) and t["D"][i, k].max() > dup: continue
        keep[i] = True
    return keep

def select_ps(tabs, to, ty, dup):
    return {u: greedy_ps(t, to, ty, dup) if t["n"] else np.zeros(0, bool) for u, t in tabs.items()}

def score_sel(tabs, sel, tols=ev.TOLS):
    tot = np.zeros((len(tols), 3))
    for u, t in tabs.items(): tot += ev.match_counts(t["C"][sel[u]], tols)
    return ev.summarize(tot, tols)

def oracle_recall(tabs, mask_fn=lambda t: np.ones(t["n"], bool), tols=(4, 8)):
    """Recall of a one-to-one greedy match using every pooled candidate (ceiling of any selection)."""
    tot = np.zeros((len(tols), 3))
    for t in tabs.values(): tot += ev.match_counts(t["C"][mask_fn(t)], tols)
    return {f"r_{tl}": round(tp / max(tp + fn, 1), 4) for tl, (tp, fp, fn) in zip(tols, tot)}

# ------------------------------------------------------------------ geometry of a duplicate pair
def _frac(p, n):
    p = np.asarray(p, np.float64); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    tt = np.linspace(0, s[-1], n); return np.stack([np.interp(tt, s, p[:, 0]), np.interp(tt, s, p[:, 1])], 1)

def merge_frac(a, b, w=0.5):
    """arc-length-fraction average of two base->tip polylines."""
    n = max(len(r4(a)), len(r4(b)), 2)
    return (1 - w) * _frac(a, n) + w * _frac(b, n)

def merge_snap(a, b, w=0.5, r=6.0):
    """move each 4-px vertex of the kept polyline a towards its nearest point on b (within r px); ends kept."""
    A = r4(a); B = feats.resample(np.asarray(b, float), 1.0)
    d = cdist(A, B); j = d.argmin(1); m = d[np.arange(len(A)), j] <= r
    out = A.copy(); out[m] = (1 - w) * A[m] + w * B[j[m]]
    return out

def outputs(tabs, sel, mode="score", dup=0.4, w=0.5):
    """Per crop: list of (polyline, kind) for the selected candidates; kind 'o' / 'y' / 'm' (merged), and the
    index of the ours candidate whose arm dict carries the tracer scalars (for EndFix), or -1.
    mode: score (keep the selected geometry), ours (a selected YOLO arm whose best cross-source duplicate is ours
    takes ours' geometry), yolo (the reverse), frac / snap (geometric merge with the best cross-source duplicate)."""
    out = {}
    for u, t in tabs.items():
        res = []
        for i in np.nonzero(sel[u])[0]:
            O = np.nonzero(t["src"] != t["src"][i])[0]
            j = O[np.argmax(t["D"][i, O])] if len(O) else -1
            has = j >= 0 and t["D"][i, j] > dup
            pi = t["polys"][i]; kind = "o" if t["src"][i] == 0 else "y"; oi = i if kind == "o" else (j if has else -1)
            if has and mode == "ours" and kind == "y": pi, kind, oi = t["polys"][j], "o", j
            elif has and mode == "yolo" and kind == "o": pi, kind = t["polys"][j], "y"
            elif has and mode in ("frac", "snap"):
                pi = (merge_frac if mode == "frac" else merge_snap)(pi, t["polys"][j], w); kind = "m"
            res.append((np.asarray(pi, np.float64), kind, oi))
        out[u] = res
    return out

def score_outputs(out, split="val", tols=ev.TOLS):
    return ev.score_polys({u: [p for p, _, _ in v] for u, v in out.items()}, split, tols)

def log(row, path=HERE / "results.jsonl"):
    open(path, "a").write(json.dumps(row) + "\n")
