"""Round 6: trace features from the px33 tip / base proximity maps, appended to a candidate dump.
python tbfeat.py DUMP.pkl TIP.npz BASE.npz OUT.pkl"""
import pickle, sys
import numpy as np
import cv2
sys.path.insert(0, '.')
from track import _sample
from scoring import resample

NTB = 11


def _wmax(M, p, r=4):
    x, y = int(round(float(p[0]))), int(round(float(p[1])))
    H, W = M.shape
    return float(M[max(0, y - r):min(H, y + r + 1), max(0, x - r):min(W, x + r + 1)].max()) if 0 <= x < W and 0 <= y < H else 0.0


def tb_features(polys, T, Bm, npk):
    out = []
    for q in polys:
        r = resample(q, 2.0)
        if len(r) < 3:
            out.append([0.0] * NTB); continue
        t = np.maximum(_sample(T, r), 0); b = np.maximum(_sample(Bm, r), 0); n = len(r)
        i0, i1 = int(0.15 * n), max(int(0.85 * n), int(0.15 * n) + 1)
        d_end = r[-1] - r[-min(4, n)]; d_end /= np.linalg.norm(d_end) + 1e-6
        d_st = r[0] - r[min(3, n - 1)]; d_st /= np.linalg.norm(d_st) + 1e-6
        beyond = _sample(T, np.array([r[-1] + 8 * d_end, r[-1] + 16 * d_end]))
        before = _sample(Bm, np.array([r[0] + 8 * d_st, r[0] + 16 * d_st]))
        out.append([_wmax(T, r[-1]), _wmax(Bm, r[0]), float(t[i0:i1].max()), float(np.argmax(t) / (n - 1)),
                    float(b[int(0.25 * n):].max()), float(np.argmax(b) / (n - 1)), float(max(beyond.max(), 0)),
                    float(max(before.max(), 0)), float(t[-1]), float(b[0]), float(npk)])
    return np.array(out, np.float32).reshape(-1, NTB)


def n_peaks(T, thr=0.5):
    m = (T >= thr) & (T == cv2.dilate(T, np.ones((9, 9), np.uint8)))
    return int(m.sum())


if __name__ == "__main__":
    D = pickle.load(open(sys.argv[1], "rb"))
    zt = np.load(sys.argv[2]); zb = np.load(sys.argv[3]); assert (zt["uids"] == zb["uids"]).all()
    ix = {u: i for i, u in enumerate(zt["uids"])}
    for d in D:
        i = ix[d["uid"]]
        T = np.clip(zt["dist"][i].astype(np.float32), 0, 1); Bm = np.clip(zb["dist"][i].astype(np.float32), 0, 1)
        f = tb_features(d["polys"], T, Bm, n_peaks(T))
        d["F"] = np.concatenate([d["F"], f], 1).astype(np.float32) if len(d["F"]) else np.zeros((0, d["F"].shape[1] + NTB), np.float32)
    pickle.dump(D, open(sys.argv[4], "wb"))
    print("ok", len(D))
