"""DIAGNOSTIC ONLY (not used for selection or the final model): is the train->val shift the bottleneck?
Compare train1000-fitted GB with a grouped 5-fold CV GB fitted on val itself."""
import sys, numpy as np
from common import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
cand, prem = sys.argv[1], sys.argv[2]
def prep(split):
    T = load(split, cand); cr = T["crops"]
    pre = [builtin_keep(c["arms"]) if prem == "builtin" else np.ones(len(c["arms"]), bool) for c in cr]
    y = labels(cr, pre) if prem == "builtin" else [((c["C"].min(1) if c["ngt"] else np.full(len(m), 99.)) <= 8).astype(int) for c, m in zip(cr, pre)]
    X = np.concatenate([c["X"][m] for c, m in zip(cr, pre)]); Y = np.concatenate([yy[m] for yy, m in zip(y, pre)])
    G = np.concatenate([[c["group"]] * int(m.sum()) for c, m in zip(cr, pre)])
    return T["names"], np.nan_to_num(X, nan=0, posinf=99, neginf=-99), Y, G
names, Xt, Yt, _ = prep("train1000"); _, Xv, Yv, Gv = prep("val")
mk = lambda: HistGradientBoostingClassifier(learning_rate=0.05, max_iter=100, max_leaf_nodes=8, min_samples_leaf=40, l2_regularization=1.0, random_state=0)
p_tr = mk().fit(Xt, Yt).predict_proba(Xv)[:, 1]
p_cv = np.zeros(len(Yv))
for a, b in GroupKFold(5).split(Xv, Yv, Gv): p_cv[b] = mk().fit(Xv[a], Yv[a]).predict_proba(Xv[b])[:, 1]
print("AUC train-fit", roc_auc_score(Yv, p_tr), "val-CV", roc_auc_score(Yv, p_cv))
for n in ["p0_invalid", "cont_mean", "cont_min", "lost_max", "tip_score", "sup_mean", "step_len"]:
    if n in names: i = names.index(n); a = roc_auc_score(Yv, Xv[:, i]); print(n, round(max(a, 1 - a), 3), "+" if a > .5 else "-")
