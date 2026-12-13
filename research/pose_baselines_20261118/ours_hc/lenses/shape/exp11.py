"""Fit the fast filter on train1000 (targets y8 / y4 / both), sweep tau on val."""
import sys, json, pickle
sys.path.insert(0, "$CAMPAIGN/ours_hc/lenses/shape")
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from common import load_arms, score_all, HERE
tr = np.load(HERE / "dsfast_train1000.npz"); va = np.load(HERE / "dsfast_val.npz")
arms = load_arms("val")
def sweep(p, tag, taus):
    for tau in taus:
        keep = {}
        for u, k, pp in zip(va["uid"], va["k"], p):
            if pp >= tau: keep.setdefault(u, []).append(int(k))
        sc = score_all({u: [arms[u][k]["polyline"] for k in keep.get(u, [])] for u in arms})
        print(f"{tag} tau={tau:.4f} F1@4 {sc['f1_4']:.4f} F1@8 {sc['f1_8']:.4f} (P {sc['p_8']:.4f} R {sc['r_8']:.4f}) @2 {sc['f1_2']:.4f} @3 {sc['f1_3']:.4f} @6 {sc['f1_6']:.4f}", flush=True)
        with open(HERE / "results.jsonl", "a") as f:
            f.write(json.dumps(dict(name=f"{tag} tau={tau:.4f}", split="val", **{k: float(v) for k, v in sc.items()})) + "\n")
for y in sys.argv[1:]:
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0, random_state=0)
    clf.fit(tr["X"], tr[y]); p = clf.predict_proba(va["X"])[:, 1]
    print("fast", y, "AUC y8", round(roc_auc_score(va["y8"], p), 4), "y4", round(roc_auc_score(va["y4"], p), 4), flush=True)
    np.save(HERE / f"pval_fast_{y}.npy", p); pickle.dump(clf, open(HERE / f"clf_fast_{y}.pkl", "wb"))
    sweep(p, f"E11 fast filter target={y} (train1000 fit) drop p<tau", list(np.quantile(p, [0.06, 0.08, 0.10, 0.12, 0.14])))
