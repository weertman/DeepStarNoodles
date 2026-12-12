from fit_filter import *
from sklearn.ensemble import HistGradientBoostingClassifier
variants = {
 "lr": (make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000)), "y8", None),
 "hgb_y4": (HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0, random_state=0), "y4", None),
 "hgb_small": (HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=80, l2_regularization=1.0, random_state=0), "y8", None),
 "hgb_nodup": (HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0, random_state=0), "y8",
               [i for i, n in enumerate(names) if not n.startswith("nn_") and n not in ("n_longer_close", "n_close")]),
}
for tag, (clf, y, cols) in variants.items():
    cols = cols or list(range(len(names)))
    clf.fit(tr["X"][:, cols], tr[y]); p = clf.predict_proba(va["X"][:, cols])[:, 1]
    print(tag, "AUC y8", round(roc_auc_score(va["y8"], p), 4), "y4", round(roc_auc_score(va["y4"], p), 4), flush=True)
    np.save(HERE / f"pval_{tag}.npy", p)
    qs = np.quantile(p, [0.04, 0.06, 0.08, 0.10])
    sweep(p, f"E07 filter {tag} (train1000 fit) drop p<tau", list(qs))
