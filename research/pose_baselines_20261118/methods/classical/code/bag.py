"""Round 3: bagged trace classifier (K HGB models with different seeds / early-stopping splits, scores averaged).
python bag.py --dumps a,b --val v --k 5 [--save out.pkl]"""
import argparse, pickle, sys
import numpy as np
sys.path.insert(0, '.')
from trace_ctx import evaluate
from sklearn.ensemble import HistGradientBoostingClassifier


class Bag:
    def __init__(self, models):
        self.models = models

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dumps"); ap.add_argument("--val"); ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--save"); ap.add_argument("--sub", type=float, default=1.0)
    ap.add_argument("--tol", type=float, default=8.0)  # round 6: label tolerance (Chamfer px) of a positive trace
    a = ap.parse_args()
    D = sum([pickle.load(open(p, "rb")) for p in a.dumps.split(",")], [])
    V = pickle.load(open(a.val, "rb"))
    D = [d for d in D if len(d["F"])]
    ms = []
    for s in range(a.k):
        rng = np.random.default_rng(s)
        idx = rng.choice(len(D), int(len(D) * a.sub), replace=a.sub < 1.0 and False) if a.sub < 1.0 else np.arange(len(D))
        X = np.concatenate([D[i]["F"] for i in idx]); y = np.concatenate([D[i]["y"] for i in idx]) <= a.tol
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, early_stopping=True,
                                           validation_fraction=0.15, n_iter_no_change=30, random_state=100 + s).fit(X, y)
        ms.append(m)
    import bag as _bagmod; clf = _bagmod.Bag(ms)  # picklable as bag.Bag
    Sv = [clf.predict_proba(d["F"])[:, 1] if len(d["F"]) else np.zeros(0) for d in V]
    for thr in (0.25, 0.3, 0.35, 0.4):
        print("bag", a.k, "thr", thr, "P R F1 gF1 %.4f %.4f %.4f %.4f" % evaluate(V, Sv, thr), flush=True)
    if a.save:
        pickle.dump({"clf": clf, "cfg": D[0].get("ccfg")}, open(a.save, "wb"))
