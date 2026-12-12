"""Round 6: selection with a second, regression model of the trace's Chamfer distance to the nearest GT arm.
Hypothesis: NMS keeps the highest-P candidate of an overlapping group, but P(match <= 8 px) does not rank
near-duplicates by alignment; ordering the group by predicted Chamfer should keep the better-aligned one.
python sel6.py prep  -> caches OOF/val scores in runs/sel6/
python sel6.py eval  -> grid of selection variants on val"""
import pickle, sys, os
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '.')
import bag  # noqa
import cv2
from scoring import match_arms
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
M = "$CAMPAIGN/methods/classical"
OUT = M + "/runs/sel6"; os.makedirs(OUT, exist_ok=True)
DUMPS = [M + "/runs/ctx/ho_px29g3m24.pkl", M + "/runs/ctx/ho_px28g3m24.pkl"]
VAL = M + "/runs/ctx/val_px29g3m24.pkl"; BAG = M + "/runs/px29/trace_clf_g3m24_34bag5.pkl"


def clf(seed=0):
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, early_stopping=True,
                                          validation_fraction=0.15, n_iter_no_change=30, random_state=100 + seed)


def reg(seed=0):
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, early_stopping=True,
                                         validation_fraction=0.15, n_iter_no_change=30, random_state=200 + seed)


def ytr(y):
    return np.log1p(np.minimum(y, 40.0))


def prep():
    D = sum([pickle.load(open(p, "rb")) for p in DUMPS], [])
    D = [d for d in D if len(d["F"])]
    uids = sorted(set(d["uid"] for d in D)); fo = {u: i % 5 for i, u in enumerate(uids)}
    fold = np.array([fo[d["uid"]] for d in D])
    Pc = [None] * len(D); Pr = [None] * len(D)
    for f in range(5):
        tr = np.where(fold != f)[0]
        X = np.concatenate([D[i]["F"] for i in tr]); y = np.concatenate([D[i]["y"] for i in tr])
        c = clf().fit(X, y <= 8.0); r = reg().fit(X, ytr(y))
        for i in np.where(fold == f)[0]:
            Pc[i] = c.predict_proba(D[i]["F"])[:, 1]; Pr[i] = r.predict(D[i]["F"])
        print("fold", f, flush=True)
    X = np.concatenate([d["F"] for d in D]); y = np.concatenate([d["y"] for d in D])
    R = [reg(s).fit(X, ytr(y)) for s in range(3)]
    V = pickle.load(open(VAL, "rb")); B = pickle.load(open(BAG, "rb"))["clf"]
    Vc = [B.predict_proba(d["F"])[:, 1] if len(d["F"]) else np.zeros(0) for d in V]
    Vr = [np.mean([r.predict(d["F"]) for r in R], 0) if len(d["F"]) else np.zeros(0) for d in V]
    pickle.dump(dict(Pc=Pc, Pr=Pr, fold=fold), open(OUT + "/oof.pkl", "wb"))
    pickle.dump(dict(Vc=Vc, Vr=Vr), open(OUT + "/val_scores.pkl", "wb"))
    pickle.dump(R, open(OUT + "/reg3.pkl", "wb"))


def select2(d, acc, order, thr, nf=0.3, nr=3):
    m = np.zeros((512, 512), np.uint8); out = []
    idx = np.where(acc >= thr)[0]
    for k in idx[np.argsort(-order[idx])]:
        q = d["polys"][k]; qi = np.clip(np.round(q).astype(int), 0, 511)
        if m[qi[:, 1], qi[:, 0]].mean() > nf:
            continue
        out.append(q); cv2.polylines(m, [np.round(q).astype(np.int32)], False, 1, thickness=2 * nr + 1)
    return out


V = None; S = None


def _ev(args):
    mode, lam, thr, nf = args
    tp = fp = fn = 0; G = {}
    for d, c, r in zip(V, S["Vc"], S["Vr"]):
        if not len(c):
            m = match_arms([], d["gt"])
        else:
            if mode == "p":
                acc, order = c, c
            elif mode == "mix":  # order by p * exp(-lam * predicted log-chamfer)
                acc, order = c, np.log(c + 1e-6) - lam * r
            elif mode == "mixacc":  # accept and order by the combined score
                sc = np.log(c + 1e-6) - lam * r; acc, order = sc, sc
            m = match_arms(select2(d, acc, order, thr, nf), d["gt"])
        tp += m["tp"]; fp += m["fp"]; fn += m["fn"]
        g = G.setdefault(d["group"], np.zeros(3)); g += [m["tp"], m["fp"], m["fn"]]
    f = lambda a, b, c_: 2 * a / max(2 * a + b + c_, 1)
    return args, tp / max(tp + fp, 1), tp / max(tp + fn, 1), f(tp, fp, fn), float(np.mean([f(*g) for g in G.values()]))


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep()
    else:
        V = pickle.load(open(VAL, "rb")); S = pickle.load(open(OUT + "/val_scores.pkl", "rb"))
        grid = [("p", 0, 0.3, 0.3), ("p", 0, 0.3, 0.2)]
        for lam in (0.5, 1, 2, 4):
            for thr in (0.25, 0.3, 0.35):
                grid.append(("mix", lam, thr, 0.3))
        for lam in (0.5, 1, 2):
            for thr in (np.log(0.3) - lam * np.log1p(6), np.log(0.3) - lam * np.log1p(8), np.log(0.3) - lam * np.log1p(10)):
                grid.append(("mixacc", lam, float(thr), 0.3))
        with Pool(4) as p:
            for a, P, R_, F, g in p.imap(_ev, grid):
                print(a, "P R F1 gF1 %.4f %.4f %.4f %.4f" % (P, R_, F, g), flush=True)
