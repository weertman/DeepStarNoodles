import sys, pickle
from feats import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
tr = np.load(f"{SCR}/ds_train_t02_0.05_4.npz"); va = np.load(f"{SCR}/ds_val_t02_0.05_4.npz")
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)
clf.fit(tr["X"], tr["Y"] <= 4)
pv = clf.predict_proba(va["X"])[:, 1]
print("val AUC p4", roc_auc_score(va["Y"] <= 4, pv))
pickle.dump((clf, list(range(tr["X"].shape[1])), list(tr["names"])), open("clf_v1_4px.pkl", "wb"))
np.save(f"{SCR}/pv_v1_4px.npy", pv)
pv8 = np.load(f"{SCR}/pv_v1.npy"); m = va["Y"] <= 8
print("among <=8 positives, AUC of p4 / p8 for <=4:", roc_auc_score(va["Y"][m] <= 4, pv[m]), roc_auc_score(va["Y"][m] <= 4, pv8[m]))
