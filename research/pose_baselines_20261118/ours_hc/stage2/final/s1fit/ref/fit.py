"""Fit an arm classifier on train1000, sweep the keep threshold on val.
usage: fit.py CAND PRE MODEL [--nms] [--drop feat,feat]"""
import sys, time, argparse, numpy as np
from common import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ap = argparse.ArgumentParser(); ap.add_argument("cand"); ap.add_argument("pre"); ap.add_argument("model")
ap.add_argument("--drop", default=""); ap.add_argument("--keep", default=""); ap.add_argument("--tag", default="")
ap.add_argument("--nms", default="")  # e.g. "ov0.55,id1.2"
ap.add_argument("--tcand", default=""); ap.add_argument("--tpre", default="")
ap.add_argument("--ltol", type=float, default=8); ap.add_argument("--ltol2", type=float, default=0); ap.add_argument("--w2", type=float, default=0.5); ap.add_argument("--uniq", type=int, default=1)
ap.add_argument("--lr", type=float, default=0.05); ap.add_argument("--iters", type=int, default=300); ap.add_argument("--leaf", type=int, default=31)
a = ap.parse_args()

def prep(split, cand, prem):
    T = load(split, cand); cr = T["crops"]
    pre = [builtin_keep(c["arms"]) if prem == "builtin" else np.ones(len(c["arms"]), bool) for c in cr]
    return T["names"], cr, pre
names, TR, TRpre = prep("train1000", a.tcand or a.cand, a.tpre or a.pre); _, VA, VApre = prep("val", a.cand, a.pre)
cols = [i for i, n in enumerate(names) if n not in a.drop.split(",") and (not a.keep or n in a.keep.split(","))]
def XY(cr, pre):
    if a.uniq: y = labels(cr, pre, a.ltol)
    else: y = [((c["C"].min(1) if c["ngt"] else np.full(len(m), 99.)) <= a.ltol).astype(int) for c, m in zip(cr, pre)]
    if a.model == "reg": y = [np.log(np.clip(c["C"].min(1) if c["ngt"] else np.full(len(m), 40.), 0.5, 40)) for c, m in zip(cr, pre)]
    X = np.concatenate([c["X"][m][:, cols] for c, m in zip(cr, pre)]); Y = np.concatenate([yy[m] for yy, m in zip(y, pre)])
    return np.nan_to_num(X, nan=0, posinf=99, neginf=-99), Y
Xtr, Ytr = XY(TR, TRpre)
if a.model == "gb":
    clf = HistGradientBoostingClassifier(learning_rate=a.lr, max_iter=a.iters, max_leaf_nodes=a.leaf, min_samples_leaf=40, l2_regularization=1.0, random_state=0)
elif a.model == "reg":
    from sklearn.ensemble import HistGradientBoostingRegressor
    clf = HistGradientBoostingRegressor(learning_rate=a.lr, max_iter=a.iters, max_leaf_nodes=a.leaf, min_samples_leaf=40, random_state=0)
else:
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
t = time.time(); clf.fit(Xtr, Ytr); fit_s = time.time() - t
clf2 = None
if a.ltol2:
    import copy
    lt = a.ltol; a.ltol = a.ltol2; Xtr2, Ytr2 = XY(TR, TRpre); a.ltol = lt
    clf2 = copy.deepcopy(clf).fit(Xtr2, Ytr2)
base = score_masks(VA, VApre)
# val probabilities per crop
t = time.time()
def prob(X):
    X = np.nan_to_num(X, nan=0, posinf=99, neginf=-99)
    if a.model == "reg": return 1.0 / (1.0 + np.exp(2.0 * (clf.predict(X) - np.log(8.0))))   # monotone map of predicted cost
    p = clf.predict_proba(X)[:, 1]
    if clf2 is not None: p = (1 - a.w2) * p + a.w2 * clf2.predict_proba(X)[:, 1]
    return p
P = [prob(c["X"][:, cols]) if len(c["X"]) else np.zeros(0) for c in VA]
pred_ms = 1000 * (time.time() - t) / len(VA)

def nms_mask(c, p, pre, thr, ov_t, id_t):
    keep = np.zeros(len(p), bool); P_ = c["P"]
    for i in np.argsort(-p):
        if not pre[i] or p[i] < thr: continue
        k = np.nonzero(keep)[0]
        if len(k) and np.any((P_["ov"][i, k] >= ov_t) & (P_["idd"][i, k] <= id_t)): continue
        keep[i] = True
    return keep

rows = []
for thr in np.round(np.arange(0.05, 0.951, 0.025), 3):
    if a.nms:
        ov_t, id_t = [float(s[2:]) for s in a.nms.split(",")]
        masks = [nms_mask(c, p, m, thr, ov_t, id_t) for c, p, m in zip(VA, P, VApre)]
    else:
        masks = [m & (p >= thr) for m, p in zip(VApre, P)]
    s = score_masks(VA, masks); s["thr"] = float(thr); rows.append(s)
best = max(rows, key=lambda r: r["f8"]); best4 = max(rows, key=lambda r: r["f4"]); bestsum = max(rows, key=lambda r: r["f8"] + r["f4"]); bestm = max(rows, key=lambda r: min(r["f8"] - 0.799, r["f4"] - 0.596))
# precision at fixed recall (baseline recall of the pre set)
atr = [r for r in rows if r["r8"] >= base["r8"]]
p_at_r = max(atr, key=lambda r: r["p8"]) if atr else None
print(f"cand={a.cand} pre={a.pre} model={a.model} nms={a.nms} drop={a.drop} ntrain={len(Ytr)} pos={Ytr.mean():.3f} fit {fit_s:.1f}s pred {pred_ms:.2f} ms/crop")
print("pre-set:", base)
if "-v" in sys.argv[0:0]: pass
print("BEST", best); print("BEST4", best4); print("BESTSUM", bestsum); print("BESTMARGIN", bestm, "margin", round(min(bestm["f8"] - 0.799, bestm["f4"] - 0.596), 4)); print("P@R>=base", p_at_r)
log(dict(exp=a.tag or f"{a.cand}-{a.pre}-{a.model}-{a.nms}-{a.drop}", cand=a.cand, pre=a.pre, model=a.model, nms=a.nms, drop=a.drop,
         keep=a.keep, gb=[a.lr, a.iters, a.leaf], pre_set=base, ltol=a.ltol, uniq=a.uniq, best=best, best4=best4, bestsum=bestsum, bestmargin=bestm, ltol2=a.ltol2, w2=a.w2, tcand=a.tcand, tpre=a.tpre, p_at_base_r=p_at_r, pred_ms=pred_ms, curve=rows))
if a.model == "gb" and "--imp" in sys.argv: pass
import pickle; pickle.dump(dict(clf=clf, clf2=clf2, w2=a.w2, cols=[names[i] for i in cols]), open(f"{L}/models/{a.tag or 'last'}.pkl", "wb"))
