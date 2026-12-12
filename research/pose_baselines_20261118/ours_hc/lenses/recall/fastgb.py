"""Vectorised numpy predictor for a fitted sklearn HistGradientBoostingClassifier (binary, numeric features).

sklearn's predict_proba walks the 300 trees one by one with thread-pool overhead (~30 ms per call); this
walks all (sample, tree) pairs at once and returns identical probabilities (checked in chk_fastgb.py)."""
import numpy as np


class FastGB:
    def __init__(self, clf):
        trees = [p[0].nodes for p in clf._predictors]
        offs = np.cumsum([0] + [len(t) for t in trees[:-1]])
        allnodes = np.concatenate(trees)
        self.feat = allnodes["feature_idx"].astype(np.int64)
        self.thr = allnodes["num_threshold"].astype(np.float64)
        self.left = allnodes["left"].astype(np.int64) + np.repeat(offs, [len(t) for t in trees])
        self.right = allnodes["right"].astype(np.int64) + np.repeat(offs, [len(t) for t in trees])
        self.leaf = allnodes["is_leaf"].astype(bool)
        self.mleft = allnodes["missing_go_to_left"].astype(bool)
        self.value = allnodes["value"].astype(np.float64)
        self.roots = offs.astype(np.int64)
        self.depth = int(allnodes["depth"].max()) + 1
        self.base = float(np.ravel(clf._baseline_prediction)[0])

    def predict_proba1(self, X):
        X = np.asarray(X, np.float64)
        n = len(X)
        if n == 0:
            return np.zeros(0)
        node = np.broadcast_to(self.roots, (n, len(self.roots))).copy()
        rows = np.arange(n)[:, None]
        for _ in range(self.depth):
            lf = self.leaf[node]
            if lf.all():
                break
            x = X[rows, self.feat[node]]
            go_left = np.where(np.isnan(x), self.mleft[node], x <= self.thr[node])
            nxt = np.where(go_left, self.left[node], self.right[node])
            node = np.where(lf, node, nxt)
        raw = self.base + self.value[node].sum(1)
        return 1.0 / (1.0 + np.exp(-raw))
