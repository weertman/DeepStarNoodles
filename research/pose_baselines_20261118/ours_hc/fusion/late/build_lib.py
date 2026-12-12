"""Deployable late-fusion post-processing for a batch of crops (used for timing and an equivalence check).
Inputs per crop: ours WIDE tracer arm dicts, YOLO raw candidates (score, 12 keypoints, keypoint conf, base_keep),
Hydra logits. Output: fused polylines."""
import numpy as np
import fl
from s1dec import feats

def yolo_arms(kp, raw):
    H, Wd = raw.shape[-2:]; arms = []
    for p in kp:
        p = np.asarray(p, np.float64); q = feats.resample(p, 4.0)
        xi = np.clip(np.rint(q[:, 0]).astype(int), 0, Wd - 1); yi = np.clip(np.rint(q[:, 1]).astype(int), 0, H - 1)
        arms.append(dict(polyline=q.astype(np.float32), tip_score=np.nan, base_score=np.nan,
                         length_px=float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()), steps=np.nan,
                         state_confidence=np.nan, identity=raw[10:18, yi, xi].mean(1)))
    return arms

def fuse_batch(ub, VA, rn, raw_t, M, R1, EF, TO, TY, DUP, MERGE):
    nf = len(feats.FAST_NAMES); C1 = R1.cols
    recs = []
    for u, raw in zip(ub, rn):
        c0 = VA["crops"][u]; A = c0["arms_o"]
        X, _ = feats.arm_features_fast(A, raw) if A else (np.zeros((0, nf), np.float32), {})
        ya = yolo_arms(c0["poly_y"], raw)
        Xy = feats.arm_features_fast(ya, raw)[0] if ya else np.zeros((0, nf), np.float32)
        recs.append(dict(n_o=len(A), n_y=len(ya), X_o=X, X_y=Xy, poly_o=[np.asarray(a["polyline"], np.float64) for a in A],
                         poly_y=c0["poly_y"], id_o=np.array([a["identity"] for a in A], np.float64).reshape(-1, 8),
                         id_y=np.array([a["identity"] for a in ya], np.float64).reshape(-1, 8), arms_o=A,
                         y_score=c0["y_score"], y_kconf=c0["y_kconf"], y_base_keep=c0["y_base_keep"]))
    # stage-1 arm score s1 (batched over the crops)
    Xo = np.concatenate([r["X_o"] for r in recs]); s = np.zeros(len(Xo))
    if len(Xo):
        Z = fl.nnz(Xo[:, C1]); s = (1 - R1.w2) * R1.clf.predict_proba(Z)[:, 1] + R1.w2 * R1.clf2.predict_proba(Z)[:, 1]
    o = 0
    for r in recs: r["s1"] = s[o:o + r["n_o"]]; o += r["n_o"]
    tabs = [fl.crop_tables(r, "s1") for r in recs]
    # fused arm score and pair-duplicate probability (one predict call per model for the batch)
    XA = np.concatenate([t["X"][:, M["cols"]] for t in tabs]); XA = fl.nnz(XA)
    sa = 0.5 * M["arm"][0].predict_proba(XA)[:, 1] + 0.5 * M["arm"][1].predict_proba(XA)[:, 1] if len(XA) else np.zeros(0)
    PF = np.concatenate([t["PF"] for t in tabs]); dp = M["pair"].predict_proba(fl.nnz(PF))[:, 1] if len(PF) else np.zeros(0)
    o = q = 0; sel = {}; T = {}
    for u, t in zip(ub, tabs):
        n = t["n"]; t["s"] = sa[o:o + n]; o += n; t["D"] = np.zeros((n, n)); k = len(t["ij"])
        if k: I, J = t["ij"].T; t["D"][I, J] = dp[q:q + k]; t["D"][J, I] = dp[q:q + k]
        q += k; T[u] = t; sel[u] = fl.greedy_ps(t, TO, TY, DUP) if n else np.zeros(0, bool)
    outs = fl.outputs(T, sel, MERGE, DUP)
    arms_list = []
    for u in ub:
        A = VA["crops"][u]["arms_o"]; L = []
        for p, kind, oi in outs[u]:
            if oi >= 0: dd = dict(A[oi]); dd["polyline"] = p.astype(np.float32)
            else: dd = dict(polyline=fl.r4(p).astype(np.float32))
            L.append(dd)
        arms_list.append(L)
    fixed = EF.batch(raw_t, arms_list)
    return [[np.asarray(n["polyline"], float) if oi >= 0 else p for n, (p, _, oi) in zip(F, outs[u])] for u, F in zip(ub, fixed)]
