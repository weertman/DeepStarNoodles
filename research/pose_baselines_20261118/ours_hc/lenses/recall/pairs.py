"""Pair (duplicate vs distinct neighbour) dataset + classifier, fitted on train1000 with cross-fitted arm scores."""
import sys, pickle
from feats import *
from sup import chamfer
from deepstarnoodles.dataset import _resample_polyline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from scipy.spatial.distance import cdist

def onesided(A, Bp):
    D = cdist(A, Bp); return D.min(1).mean(), D.min(0).mean(), D.min(1).max()

def pair_feats(a, b):
    """a = higher-ranked (kept), b = candidate to drop."""
    A, Bp = a["_rs"], b["_rs"]
    ba, ab, bmax = onesided(Bp, A)
    td = float(np.linalg.norm(a["polyline"][-1] - b["polyline"][-1])); bd = float(np.linalg.norm(a["polyline"][0] - b["polyline"][0]))
    return [ba, ab, 0.5 * (ab + ba), bmax, td, bd, float(np.linalg.norm(a["identity"] - b["identity"])),
            b["length_px"] / max(a["length_px"], 1), a["length_px"], b["length_px"], a["p"], b["p"], a["p4"], b["p4"],
            float(b["stop_reason"] == "base"), float(a["stop_reason"] == "base"), a["tip_score"], b["tip_score"]]
PNAMES = ["ba", "ab", "sym", "bmax", "tipd", "based", "idd", "lenratio", "La", "Lb", "pa", "pb", "p4a", "p4b", "b_base", "a_base", "tipa", "tipb"]

from fastres import resample_polyline as _fast_resample

def prep(arms):
    for a in arms: a["_rs"] = _fast_resample(np.asarray(a["polyline"], float), spacing=2.0)

def pair_rows(arms, C=None, pre_r=12.0):
    order = sorted(range(len(arms)), key=lambda i: -arms[i]["p4"])
    X, Y = [], []
    for ii, i in enumerate(order):
        for j in order[ii + 1:]:
            a, b = arms[i], arms[j]
            if 0.5 * sum(onesided(b["_rs"], a["_rs"])[:2]) >= pre_r: continue
            X.append(pair_feats(a, b))
            if C is not None:
                keep_b = C[j].min() <= 8 and (np.argmin(C[j]) != np.argmin(C[i]) or C[i].min() > 8)
                Y.append(0 if keep_b else 1)
    return X, Y

if __name__ == "__main__":
    dstag = sys.argv[1]; tip_thr, nms = float(sys.argv[2]), int(sys.argv[3]); out = sys.argv[4]
    import os; tr = np.load(f"{SCR}/{os.environ.get('PFX', 'ds')}_{dstag}_{tip_thr}_{nms}.npz")
    rows = {r["uid"]: r for r in hc.rows("train1000")}
    grp = np.array([rows[u]["split_group_id"] for u in tr["U"]])
    p8 = np.zeros(len(tr["Y"])); p4 = np.zeros(len(tr["Y"]))
    for f, (a, b) in enumerate(GroupKFold(5).split(tr["X"], groups=grp)):
        for lab, arr in ((8, p8), (4, p4)):
            c = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)
            c.fit(tr["X"][a], tr["Y"][a] <= lab); arr[b] = c.predict_proba(tr["X"][b])[:, 1]
    d = load(dstag); k = 0; PX, PY = [], []
    EXW = pickle.load(open(f"{SCR}/extra_train.pkl", "rb")) if os.environ.get("EXTRA") else None
    for u in d["W"]:
        arms, _ = candidates(d, u, tip_thr, nms, extra=(lambda d_, u_: EXW[u_]) if EXW else None, gate=float(os.environ['GATE']) if os.environ.get('GATE') else None)
        for a in arms: a["p"], a["p4"] = p8[k], p4[k]; k += 1
        arms = [a for a in arms if a["p"] >= 0.5]
        if len(arms) < 2: continue
        prep(arms)
        gt = [np.asarray(g, float) for g in rows[u]["arms_gt"]]
        if not gt: continue
        C = np.array([[0.5 * sum(onesided(a["_rs"], g)[:2]) for g in gt] for a in arms])
        X, Y = pair_rows(arms, C); PX += X; PY += Y
    assert k == len(p8)
    PX, PY = np.array(PX, np.float32), np.array(PY)
    print("pairs", PX.shape, "dup rate", PY.mean())
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0).fit(PX, PY)
    pickle.dump(clf, open(f"pairclf_{out}.pkl", "wb"))
    np.savez(f"{SCR}/pairs_{out}.npz", X=PX, Y=PY)
