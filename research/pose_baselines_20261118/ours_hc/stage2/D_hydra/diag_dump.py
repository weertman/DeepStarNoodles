"""H27 offline: per-feature AUC on train1000 vs val, and HistGB (fit train1000) val AUC with/without feature groups."""
import pickle, sys, numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
D = pickle.load(open(sys.argv[1], "rb")); names = D["names"]
GRU = ["p0_invalid", "p0_continue", "p0_base", "cont_mean", "cont_min", "lost_max"]
def stack(s):
    X = np.concatenate([v["X"] for v in D["d"][s].values()]); mc = np.concatenate([v["mc"] for v in D["d"][s].values()])
    return np.nan_to_num(X, nan=0, posinf=99, neginf=-99), mc
Xt, mt = stack("train1000"); Xv, mv = stack("val")
print("n train", len(Xt), "pos8", (mt <= 8).mean().round(3), " n val", len(Xv), "pos8", (mv <= 8).mean().round(3))
mem = [i for i, n in enumerate(names) if n.startswith("m_")]
for i in mem:
    a = [roc_auc_score(m <= 8, X[:, i]) for X, m in ((Xt, mt), (Xv, mv))]
    print(f"{names[i]:16s} AUC8 train {a[0]:.3f} val {a[1]:.3f} | median train {np.median(Xt[:, i]):.3f} val {np.median(Xv[:, i]):.3f}")
base = [i for i, n in enumerate(names) if n not in GRU and not n.startswith("m_")]
HP = dict(learning_rate=0.03, max_iter=300, max_leaf_nodes=8, min_samples_leaf=40, l2_regularization=1.0, random_state=0)
for tag, cols in (("base", base), ("base+mem", base + mem)):
    for tol in (8, 4):
        c = HistGradientBoostingClassifier(**HP).fit(Xt[:, cols], mt <= tol)
        print(tag, tol, "val AUC", round(roc_auc_score(mv <= tol, c.predict_proba(Xv[:, cols])[:, 1]), 4))
