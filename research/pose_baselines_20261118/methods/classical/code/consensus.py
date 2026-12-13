"""Round 3: consensus features for the trace classifier. For each candidate, how many candidates from each
generator (tracker / skeleton / geodesic) lie within 4, 8, 12 px symmetric mean Chamfer of it.
python consensus.py add --dump X.pkl --out Xc.pkl ; python consensus.py fit --dumps a,b --val v --out clf.pkl"""
import argparse, pickle, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scoring import resample

SRCS = (0, 1, 3)


def pair_chamfer(polys):
    rs = [resample(q, 3.0) for q in polys]
    own = np.concatenate([np.full(len(r), k) for k, r in enumerate(rs)])
    P = np.concatenate(rs)
    starts = np.r_[0, np.cumsum([len(r) for r in rs])[:-1]]
    Dm = cdist(P, P).astype(np.float32)
    mn = np.minimum.reduceat(Dm, starts, axis=1)          # point -> nearest point of candidate j
    A = np.add.reduceat(mn, starts, axis=0) / np.array([len(r) for r in rs])[:, None]
    return (A + A.T) / 2


def cons_features(F, polys):
    n = len(polys)
    if n == 0:
        return np.zeros((0, 3 * len(SRCS) + 3), np.float32)
    C = pair_chamfer(polys); np.fill_diagonal(C, 99.0)
    src = F[:, 27].astype(int)
    out = []
    for t in (4.0, 8.0, 12.0):
        near = C <= t
        for s in SRCS:
            out.append((near & (src[None, :] == s)).sum(1))
    out.append(np.sort(C, 1)[:, 0]); out.append(np.sort(C, 1)[:, min(2, n - 1)])
    out.append((C <= 8).sum(1) / n)
    return np.stack(out, 1).astype(np.float32)


def _add(d):
    d = dict(d); d["Fc"] = cons_features(d["F"], d["polys"]) if len(d["F"]) else np.zeros((0, 12), np.float32)
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--dump"); ap.add_argument("--out")
    ap.add_argument("--dumps"); ap.add_argument("--val"); ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    if a.mode == "add":
        D = pickle.load(open(a.dump, "rb"))
        with Pool(a.procs) as p:
            D = p.map(_add, D, chunksize=8)
        pickle.dump(D, open(a.out, "wb")); print("done", len(D))
    elif a.mode == "fit":
        from trace_ctx import hgb, evaluate
        D = sum([pickle.load(open(p, "rb")) for p in a.dumps.split(",")], [])
        V = pickle.load(open(a.val, "rb"))
        for use in (0, 1):
            fx = (lambda d: np.concatenate([d["F"], d["Fc"]], 1)) if use else (lambda d: d["F"])
            X = np.concatenate([fx(d) for d in D if len(d["F"])]); y = np.concatenate([d["y"] for d in D if len(d["F"])]) <= 8.0
            clf = hgb().fit(X, y)
            Sv = [clf.predict_proba(fx(d))[:, 1] if len(d["F"]) else np.zeros(0) for d in V]
            for thr in (0.25, 0.3, 0.35, 0.4):
                print("cons" if use else "base", "thr", thr, "P R F1 gF1 %.4f %.4f %.4f %.4f" % evaluate(V, Sv, thr), flush=True)
            if use and a.out:
                pickle.dump({"clf": clf, "cfg": D[0].get("ccfg"), "cons": 1}, open(a.out, "wb"))
