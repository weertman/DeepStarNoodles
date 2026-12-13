"""Learned duplicate classifier on arm pairs (fit on train1000) + NMS ordered by the arm classifier.
usage: fit_pair.py CAND ARM_MODEL_TAG"""
import sys, pickle, time, numpy as np
from common import *
from sklearn.ensemble import HistGradientBoostingClassifier
cand, mtag = sys.argv[1], sys.argv[2]
M = pickle.load(open(f"{L}/models/{mtag}.pkl", "rb"))
def armprob(X):
    X = np.nan_to_num(X[:, [NAMES.index(c) for c in M["cols"]]], nan=0, posinf=99, neginf=-99)
    p = M["clf"].predict_proba(X)[:, 1]
    if M.get("clf2") is not None: p = (1 - M["w2"]) * p + M["w2"] * M["clf2"].predict_proba(X)[:, 1]
    return p
PN = ["ch", "ov", "fon_ij", "fon_ji", "idd", "sep", "lratio", "base_d", "tip_d", "tsc_min", "tsc_max", "hb_sum", "len_min"]
def pairs(c, cand_ch=25.0):
    P = c["P"]; X = c["X"]; n = len(X)
    if n < 2: return np.zeros((0, 2), int), np.zeros((0, len(PN)))
    I, J = np.nonzero(np.triu(P["ch"] < cand_ch, 1) | np.triu(P["ov"] > 0.2, 1))
    A = c["arms"]
    b = np.array([np.asarray(a["polyline"])[0] for a in A]); t = np.array([np.asarray(a["polyline"])[-1] for a in A])
    L_ = np.array([a["length_px"] for a in A]); ts = np.array([a["tip_score"] for a in A]); hb = np.array([a["base_score"] > 0 for a in A], float)
    F = np.column_stack([P["ch"][I, J], P["ov"][I, J], P["fon"][I, J], P["fon"][J, I], P["idd"][I, J], P["sep"][I, J],
                         np.minimum(L_[I], L_[J]) / np.maximum(np.maximum(L_[I], L_[J]), 1e-3),
                         np.linalg.norm(b[I] - b[J], axis=1), np.linalg.norm(t[I] - t[J], axis=1),
                         np.minimum(ts[I], ts[J]), np.maximum(ts[I], ts[J]), hb[I] + hb[J], np.minimum(L_[I], L_[J])])
    return np.stack([I, J], 1), F
T = load("train1000", cand); NAMES = T["names"]
Xs, Ys = [], []
for c in T["crops"]:
    ij, F = pairs(c)
    if not len(ij) or not c["ngt"]: continue
    g = c["C"].argmin(1); mc = c["C"].min(1)
    ok = (mc[ij[:, 0]] <= 12) & (mc[ij[:, 1]] <= 12)
    Xs.append(F[ok]); Ys.append((g[ij[ok, 0]] == g[ij[ok, 1]]).astype(int))
Xp, Yp = np.concatenate(Xs), np.concatenate(Ys)
pc = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=40, random_state=0).fit(Xp, Yp)
print("train pairs", len(Yp), "dup rate", Yp.mean().round(3))
V = load("val", cand)["crops"]
t0 = time.time()
PV = [armprob(c["X"]) if len(c["X"]) else np.zeros(0) for c in V]
DV = []
for c in V:
    ij, F = pairs(c); n = len(c["X"]); Dm = np.zeros((n, n))
    if len(ij): pd = pc.predict_proba(F)[:, 1]; Dm[ij[:, 0], ij[:, 1]] = pd; Dm[ij[:, 1], ij[:, 0]] = pd
    DV.append(Dm)
ms = 1000 * (time.time() - t0) / len(V)
def nms(p, Dm, thr, dt):
    keep = np.zeros(len(p), bool)
    for i in np.argsort(-p):
        if p[i] < thr: break
        k = np.nonzero(keep)[0]
        if len(k) and Dm[i, k].max() > dt: continue
        keep[i] = True
    return keep
res = []
for dt in (0.3, 0.4, 0.5, 0.6, 0.7):
    for thr in np.round(np.arange(0.25, 0.701, 0.025), 3):
        s = score_masks(V, [nms(p, Dm, thr, dt) for p, Dm in zip(PV, DV)]); s.update(thr=float(thr), dt=dt); res.append(s)
best = max(res, key=lambda r: r["f8"]); bm = max(res, key=lambda r: min(r["f8"] - 0.799, r["f4"] - 0.596))
print("pair+arm ms/crop", round(ms, 2)); print("BEST", best); print("BESTMARGIN", bm, round(min(bm["f8"] - 0.799, bm["f4"] - 0.596), 4))
log(dict(exp=f"pair_{cand}_{mtag}", best=best, bestmargin=bm, ms=ms, curve=res))
pickle.dump(dict(pair_clf=pc, names=PN), open(f"{L}/models/pair_{cand}_{mtag}.pkl", "wb"))
