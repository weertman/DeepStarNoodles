"""Fit an arm-quality classifier on train1000, sweep the drop threshold on val."""
import sys, json, pickle
sys.path.insert(0, "$CAMPAIGN/ours_hc/lenses/shape")
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from common import load_arms, score_all, HERE

tr = np.load(HERE / "ds_train1000.npz"); va = np.load(HERE / "ds_val.npz")
names = list(tr["names"])
arms = load_arms("val")


def sweep(p, tag, taus, log=True):
    best = None
    for tau in taus:
        keep = {}
        for (u, k), pp in zip(zip(va["uid"], va["k"]), p):
            if pp >= tau:
                keep.setdefault(u, []).append(int(k))
        preds = {u: [arms[u][k]["polyline"] for k in keep.get(u, [])] for u in arms}
        sc = score_all(preds)
        print(f"{tag} tau={tau:.3f} F1@4 {sc['f1_4']:.4f} F1@8 {sc['f1_8']:.4f} (P {sc['p_8']:.4f} R {sc['r_8']:.4f}) "
              f"@2 {sc['f1_2']:.4f} @3 {sc['f1_3']:.4f} @6 {sc['f1_6']:.4f}", flush=True)
        if log:
            with open(HERE / "results.jsonl", "a") as f:
                f.write(json.dumps(dict(name=f"{tag} tau={tau}", split="val", **{k: float(v) for k, v in sc.items()})) + "\n")
    return best


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "hgb"
    cols = [i for i, n in enumerate(names)]
    if which == "hgb":
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                             l2_regularization=1.0, random_state=0)
    else:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
    clf.fit(tr["X"][:, cols], tr["y8"])
    p = clf.predict_proba(va["X"][:, cols])[:, 1]
    print(which, "val AUC y8", roc_auc_score(va["y8"], p), "y4", roc_auc_score(va["y4"], p))
    for c in ["tip_score", "state_conf", "sup_mean", "cl_mean", "nn_one", "nn_one_longer", "length"]:
        i = names.index(c); print("  single-feature AUC", c, round(roc_auc_score(va["y8"], va["X"][:, i]), 3))
    pickle.dump(clf, open(HERE / f"filter_{which}.pkl", "wb"))
    np.save(HERE / f"pval_{which}.npy", p)
    qs = np.quantile(p, [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12])
    sweep(p, f"E06 filter {which} (train1000 fit) drop p<tau", [0.0] + list(qs[1:]))
