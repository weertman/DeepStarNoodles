import sys, pickle
from feats import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
tr = np.load(f"{SCR}/ds_train_t02_0.05_4.npz"); va = np.load(f"{SCR}/ds_val_t02_0.05_4.npz")
names = list(tr["names"])
drop = set(sys.argv[1].split(",")) if len(sys.argv) > 1 and sys.argv[1] else set()
cols = [i for i, n in enumerate(names) if n not in drop]
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)
clf.fit(tr["X"][:, cols], tr["Y"] <= 8)
pv = clf.predict_proba(va["X"][:, cols])[:, 1]
yv = va["Y"] <= 8
pinv = va["X"][:, names.index("p_inv")]
print("val AUC clf", roc_auc_score(yv, pv), "AUC -p_inv", roc_auc_score(yv, -pinv))
pickle.dump((clf, cols, names), open(f"clf_{sys.argv[2] if len(sys.argv)>2 else 'v1'}.pkl", "wb"))
np.save(f"{SCR}/pv_{sys.argv[2] if len(sys.argv)>2 else 'v1'}.npy", pv)
