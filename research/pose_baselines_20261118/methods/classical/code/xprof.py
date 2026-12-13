"""Round 3: cross-section profile features of each candidate (is the trace centred on the ridge?).
Samples the smoothed arm-centre map and the image L channel at lateral offsets -10..10 px along the candidate.
python xprof.py add --dump D.pkl --probs P.npz --split val --out D_x.pkl"""
import argparse, json, pickle, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
from track import _sample
from scoring import resample

DATA = Path("$CAMPAIGN/data")
OFF = np.arange(-10, 11, 2.0)
NX = 21


def xfeatures(polys, R, L):
    out = []
    i0 = len(OFF) // 2
    for q in polys:
        r = resample(np.asarray(q, np.float32), 2.0)
        if len(r) < 3:
            out.append(np.zeros(NX, np.float32)); continue
        t = np.gradient(r, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-6
        n = np.stack([-t[:, 1], t[:, 0]], 1)
        P = np.stack([_sample(R, r + o * n) for o in OFF], 1)      # npts x 11
        Q = np.stack([_sample(L, r + o * n) for o in (-8.0, 0.0, 8.0)], 1)
        sym = [(P[:, i0 + k] + P[:, i0 - k]).mean() / 2 for k in range(0, i0 + 1)]
        anti = [np.abs(P[:, i0 + k] - P[:, i0 - k]).mean() for k in range(1, i0 + 1)]
        am = OFF[P.argmax(1)]
        k3 = max(len(am) // 3, 1)
        f = sym + anti + [np.abs(am).mean(), (np.abs(am) <= 2).mean(), (np.abs(am) >= 6).mean(), abs(am.mean()),
                          np.abs(am[:k3]).mean(), np.abs(am[-k3:]).mean(),
                          (Q[:, 1] - (Q[:, 0] + Q[:, 2]) / 2).mean(), np.abs(Q[:, 0] - Q[:, 2]).mean(),
                          float(np.abs(np.diff(am)).mean()) if len(am) > 1 else 0.0, P.max(1).mean() - P[:, i0].mean()]
        out.append(np.array(f, np.float32))
    return np.array(out, np.float32).reshape(-1, NX)


G = {}


def _init(probs, split):
    z = np.load(probs)
    G["u2i"] = {u: i for i, u in enumerate(z["uids"])}; G["tube"] = z["tube"]
    G["rows"] = {json.loads(l)["uid"]: json.loads(l) for l in open(DATA / f"{split}.jsonl")}


def maps(img_rgb, p_tube):
    R = cv2.GaussianBlur(p_tube.astype(np.float32), (0, 0), 1.5)
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)[..., 0]
    q = np.percentile(lab, [5, 50, 95])
    L = cv2.GaussianBlur((lab - q[1]) / max(q[2] - q[0], 1e-3), (0, 0), 1.5)
    return R, L


def _add(d):
    d = dict(d)
    img = cv2.cvtColor(cv2.imread(str(DATA / G["rows"][d["uid"]]["image"])), cv2.COLOR_BGR2RGB)
    R, L = maps(img, G["tube"][G["u2i"][d["uid"]]])
    d["Fx"] = xfeatures(d["polys"], R, L)
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--dump"); ap.add_argument("--probs")
    ap.add_argument("--split", default="val"); ap.add_argument("--out"); ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--dumps"); ap.add_argument("--val"); ap.add_argument("--save")
    a = ap.parse_args()
    if a.mode == "add":
        D = pickle.load(open(a.dump, "rb"))
        with Pool(a.procs, initializer=_init, initargs=(a.probs, a.split)) as p:
            D = p.map(_add, D, chunksize=4)
        pickle.dump(D, open(a.out, "wb")); print("done", len(D), flush=True)
    elif a.mode == "fit":
        from trace_ctx import hgb, evaluate
        D = sum([pickle.load(open(p, "rb")) for p in a.dumps.split(",")], [])
        V = pickle.load(open(a.val, "rb"))
        fx = lambda d: np.concatenate([d["F"], d["Fx"]], 1)
        X = np.concatenate([fx(d) for d in D if len(d["F"])]); y = np.concatenate([d["y"] for d in D if len(d["F"])]) <= 8.0
        clf = hgb().fit(X, y)
        Sv = [clf.predict_proba(fx(d))[:, 1] if len(d["F"]) else np.zeros(0) for d in V]
        for thr in (0.25, 0.3, 0.35, 0.4, 0.45):
            print("xprof thr", thr, "P R F1 gF1 %.4f %.4f %.4f %.4f" % evaluate(V, Sv, thr), flush=True)
        if a.save:
            pickle.dump({"clf": clf, "cfg": D[0].get("ccfg"), "xprof": 1}, open(a.save, "wb"))
