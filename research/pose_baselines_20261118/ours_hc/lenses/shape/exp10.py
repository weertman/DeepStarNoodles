from fit_filter import *
tr2 = np.load(HERE / "ds2_train1000.npz"); va2 = np.load(HERE / "ds2_val.npz")
Xtr = np.hstack([tr["X"], tr2["X"]]); Xva = np.hstack([va["X"], va2["X"]]); N = names + list(tr2["names"])
S1 = ["tip_score", "base_score", "has_base", "state_conf", "step_cost", "length", "len_rel", "steps", "n_arms"] + [n for n in N if n.startswith("stop_")]
S1g = S1 + ["straightness", "turn_mean", "turn_max", "r_base", "r_tip", "r_diff"]
S2 = S1g + ["sup_mean", "sup_min", "sup_p10", "sup_frac", "cl_mean", "cl_p10", "cl_frac", "sup_base", "sup_tip", "cl_base", "cl_tip", "tip_heat_end", "base_heat_end"]
S3 = S2 + ["nn_one", "nn_one_rev", "nn_sym", "nn_len_ratio", "nn_idd", "nn_longer", "n_longer_close", "n_close", "nn_one_longer"]
for tag, S in [("S1", S1), ("S1g", S1g), ("S2", S2), ("S3", S3)]:
    cols = [N.index(n) for n in S]
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0, random_state=0)
    clf.fit(Xtr[:, cols], tr["y4"]); p = clf.predict_proba(Xva[:, cols])[:, 1]
    print(tag, len(cols), "AUC y8", round(roc_auc_score(va["y8"], p), 4), "y4", round(roc_auc_score(va["y4"], p), 4), flush=True)
    np.save(HERE / f"pval_{tag}_y4.npy", p)
    sweep(p, f"E10 filter hgb feature-set {tag} target=y4 drop p<tau", list(np.quantile(p, [0.08, 0.12])))
