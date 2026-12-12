import sys, numpy as np, pickle
from common import *
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
cand, pre_mode = sys.argv[1], sys.argv[2]
def prep(split):
    T = load(split, cand); cr = T["crops"]
    pre = [builtin_keep(c["arms"]) if pre_mode == "builtin" else np.ones(len(c["arms"]), bool) for c in cr]
    y = labels(cr, pre)
    X = np.concatenate([c["X"][m] for c, m in zip(cr, pre)]); Y = np.concatenate([yy[m] for yy, m in zip(y, pre)])
    mc = np.concatenate([(c["C"].min(1) if c["ngt"] else np.full(len(c["arms"]), 99.))[m] for c, m in zip(cr, pre)])
    return T["names"], np.nan_to_num(X, nan=0, posinf=99, neginf=-99), Y, mc
names, Xt, Yt, Mt = prep("train1000"); _, Xv, Yv, Mv = prep("val")
print("train pos", Yt.mean(), "val pos", Yv.mean())
print("min-cost quantiles train", np.percentile(Mt, [50, 75, 90, 95]).round(2), "val", np.percentile(Mv, [50, 75, 90, 95]).round(2))
for n in names:
    i = names.index(n)
    try: a = roc_auc_score(Yv, Xv[:, i]); at = roc_auc_score(Yt, Xt[:, i])
    except Exception: continue
    print(f"{n:16s} val auc {max(a,1-a):.3f}{'+' if a>=.5 else '-'}  train auc {max(at,1-at):.3f}{'+' if at>=.5 else '-'}  tr mean {Xt[:,i].mean():8.3f} va mean {Xv[:,i].mean():8.3f}")
clf = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, min_samples_leaf=40, l2_regularization=1.0, random_state=0).fit(Xt, Yt)
print("GB val AUC", roc_auc_score(Yv, clf.predict_proba(Xv)[:, 1]))
reg = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=300, min_samples_leaf=40, random_state=0).fit(Xt, np.log(np.clip(Mt, 0.5, 40)))
print("GBreg val AUC", roc_auc_score(Yv, -reg.predict(Xv)))
