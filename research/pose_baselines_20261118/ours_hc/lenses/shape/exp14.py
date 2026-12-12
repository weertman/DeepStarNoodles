"""Average of the y4 and y8 fast-filter probabilities; and a bigger HGB on y4."""
import sys, json, pickle
sys.path.insert(0, "$CAMPAIGN/ours_hc/lenses/shape")
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from common import load_arms, score_all, HERE
tr = np.load(HERE / "dsfast_train1000.npz"); va = np.load(HERE / "dsfast_val.npz"); arms = load_arms("val")
def ev(p, tag, qs):
    for q in qs:
        tau = float(np.quantile(p, q)); keep = {}
        for u, k, pp in zip(va["uid"], va["k"], p):
            if pp >= tau: keep.setdefault(u, []).append(int(k))
        sc = score_all({u: [arms[u][k]["polyline"] for k in keep.get(u, [])] for u in arms})
        print(f"{tag} q={q} tau={tau:.4f} F1@8 {sc['f1_8']:.4f} (P {sc['p_8']:.4f} R {sc['r_8']:.4f}) F1@4 {sc['f1_4']:.4f} minmargin {min(sc['f1_8']-0.7993, sc['f1_4']-0.596):+.4f}", flush=True)
        with open(HERE / "results.jsonl", "a") as f:
            f.write(json.dumps(dict(name=f"{tag} q{q} tau={tau:.4f}", split="val", **{k: float(v) for k, v in sc.items()})) + "\n")
pa = 0.5 * (np.load(HERE / "pval_fast_y4.npy") + np.load(HERE / "pval_fast_y8.npy"))
print("avg AUC y4", roc_auc_score(va["y4"], pa)); ev(pa, "E14 fast filter mean(p_y4,p_y8)", (0.08, 0.10))
clf = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.03, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=0)
clf.fit(tr["X"], tr["y4"]); pb = clf.predict_proba(va["X"])[:, 1]
print("big AUC y4", roc_auc_score(va["y4"], pb), "y8", roc_auc_score(va["y8"], pb)); ev(pb, "E14 fast filter bigger HGB y4", (0.08, 0.10))
