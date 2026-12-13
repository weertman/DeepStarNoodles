"""Fit the arm scorers (<=8 px and <=4 px) on train1000 candidates; predict val candidates."""
import sys, pickle
from feats import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
suffix, tag = sys.argv[1], sys.argv[2]   # e.g. 0.02_2 v2
import os; PFX = os.environ.get("PFX", "ds")
drop = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else set()
tr = np.load(f"{SCR}/{PFX}_train_t02_{suffix}.npz"); va = np.load(f"{SCR}/{PFX}_val_t02_{suffix}.npz")
names = list(tr["names"]); cols = [i for i, n in enumerate(names) if n not in drop]
for lab, nm in ((8, ""), (4, "_4px")):
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)
    clf.fit(tr["X"][:, cols], tr["Y"] <= lab)
    pv = clf.predict_proba(va["X"][:, cols])[:, 1]
    print(tag, lab, "val AUC", roc_auc_score(va["Y"] <= lab, pv))
    pickle.dump((clf, cols, names), open(f"clf_{tag}{nm}.pkl", "wb")); np.save(f"{SCR}/pv_{tag}{nm}.npy", pv)
