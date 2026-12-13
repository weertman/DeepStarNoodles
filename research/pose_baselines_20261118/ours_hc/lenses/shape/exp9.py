from fit_filter import *
tr2 = np.load(HERE / "ds2_train1000.npz"); va2 = np.load(HERE / "ds2_val.npz")
Xtr = np.hstack([tr["X"], tr2["X"]]); Xva = np.hstack([va["X"], va2["X"]]); allnames = names + list(tr2["names"])
for n in tr2["names"]:
    i = allnames.index(n); print("  single AUC", n, round(roc_auc_score(va["y8"], Xva[:, i]), 3))
for y in ("y8", "y4"):
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0, random_state=0)
    clf.fit(Xtr, tr[y]); p = clf.predict_proba(Xva)[:, 1]
    print("hgb+extra", y, "AUC y8", round(roc_auc_score(va["y8"], p), 4), "y4", round(roc_auc_score(va["y4"], p), 4), flush=True)
    np.save(HERE / f"pval_hgbx_{y}.npy", p); pickle.dump(clf, open(HERE / f"filter_hgbx_{y}.pkl", "wb"))
    sweep(p, f"E09 filter hgb+extra target={y} (train1000 fit) drop p<tau", list(np.quantile(p, [0.04, 0.06, 0.08, 0.10, 0.12])))
