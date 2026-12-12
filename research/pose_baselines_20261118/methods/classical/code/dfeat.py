"""Round 3: trace features from the distance-regression map (px24): the predicted distance to the nearest arm
centreline sampled along each candidate (a centred trace reads ~0, a laterally offset one reads its offset).
python dfeat.py add --dump D.pkl --dist dist.npz --out D_d.pkl ; python dfeat.py fit --dumps a,b --val v [--save]"""
import argparse, pickle, sys
from multiprocessing import Pool
import numpy as np
import cv2
sys.path.insert(0, '.')
from track import _sample
from scoring import resample
G = {}
ND = 10


def dfeatures(polys, Dm):
    out = []
    for q in polys:
        r = resample(np.asarray(q, np.float32), 2.0)
        v = _sample(Dm, r); v = np.where(v < 0, 12.0, v)
        k3 = max(len(v) // 3, 1)
        out.append([v.mean(), np.median(v), np.percentile(v, 75), v.max(), (v < 2).mean(), (v < 4).mean(), (v > 6).mean(),
                    v[:k3].mean(), v[-k3:].mean(), v[k3:-k3].mean() if len(v) > 2 * k3 else v.mean()])
    return np.array(out, np.float32).reshape(-1, ND)


def _init(path):
    z = np.load(path); G["u2i"] = {u: i for i, u in enumerate(z["uids"])}; G["dist"] = z["dist"]


def _add(d):
    d = dict(d)
    Dm = cv2.GaussianBlur(G["dist"][G["u2i"][d["uid"]]].astype(np.float32), (0, 0), 1.0)
    d["Fd"] = dfeatures(d["polys"], Dm)
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--dump"); ap.add_argument("--dist"); ap.add_argument("--out")
    ap.add_argument("--dumps"); ap.add_argument("--val"); ap.add_argument("--save"); ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    if a.mode == "add":
        D = pickle.load(open(a.dump, "rb"))
        with Pool(a.procs, initializer=_init, initargs=(a.dist,)) as p:
            D = p.map(_add, D, chunksize=4)
        pickle.dump(D, open(a.out, "wb")); print("done", len(D))
    else:
        from trace_ctx import hgb, evaluate
        D = sum([pickle.load(open(p, "rb")) for p in a.dumps.split(",")], [])
        V = pickle.load(open(a.val, "rb"))
        fx = lambda d: np.concatenate([d["F"], d["Fd"]], 1)
        X = np.concatenate([fx(d) for d in D if len(d["F"])]); y = np.concatenate([d["y"] for d in D if len(d["F"])]) <= 8.0
        clf = hgb().fit(X, y)
        Sv = [clf.predict_proba(fx(d))[:, 1] if len(d["F"]) else np.zeros(0) for d in V]
        for thr in (0.25, 0.3, 0.35, 0.4, 0.45):
            print("dfeat thr", thr, "P R F1 gF1 %.4f %.4f %.4f %.4f" % evaluate(V, Sv, thr), flush=True)
        if a.save:
            pickle.dump({"clf": clf, "cfg": D[0].get("ccfg"), "dfeat": 1}, open(a.save, "wb"))
