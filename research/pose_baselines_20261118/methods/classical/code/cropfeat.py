"""Round 6: crop-level "disc quality / layout" features appended to every candidate's trace features.
Hypothesis: a quarter of val crops have a misplaced disc centre (side / fan views, two disc blobs) and give 36% of
the false positives at precision 0.29; trace features alone cannot tell such a crop from a clean top view, so the
trace classifier uses one threshold for both. Features: disc-map strength and fragmentation, offset of the decoder
centre from the disc / tube mass, angular asymmetry of the tube mass around the centre (fan views), ring coverage.
python cropfeat.py DUMP.pkl MAPS_g3.npz OUT.pkl"""
import pickle, sys
import numpy as np
from scipy import ndimage as ndi

NCF = 16


def crop_features(T, Dm, c, rd):
    T = T.astype(np.float32); Dm = Dm.astype(np.float32)
    H, W = T.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx, dy = xx - c[0], yy - c[1]; r = np.sqrt(dx * dx + dy * dy) + 1e-3; th = np.arctan2(dy, dx)
    m = Dm > 0.5
    lab, n = ndi.label(m)
    if n:
        sz = np.sort(np.asarray(ndi.sum(m, lab, range(1, n + 1))))[::-1]
        big = int((sz >= 20).sum()); s1 = float(sz[0]); s2 = float(sz[1]) if n > 1 else 0.0
    else:
        big = 0; s1 = s2 = 0.0
    dm = float(Dm.sum()) + 1e-6
    dcx, dcy = float((Dm * xx).sum() / dm), float((Dm * yy).sum() / dm)
    Tw = T * (r > max(rd, 3.0))
    tm = float(Tw.sum()) + 1e-6
    tcx, tcy = float((Tw * xx).sum() / tm), float((Tw * yy).sum() / tm)
    a1 = np.abs((Tw * np.exp(1j * th)).sum()) / tm
    a2 = np.abs((Tw * np.exp(2j * th)).sum()) / tm
    # radial spread of the tube mass
    rmean = float((Tw * r).sum() / tm); rstd = float(np.sqrt((Tw * (r - rmean) ** 2).sum() / tm))
    # angular coverage of the tube mass on a ring at 2 rd and at the median arm radius
    def cover(R0):
        ang = np.linspace(-np.pi, np.pi, 72, endpoint=False)
        x = np.clip(np.round(c[0] + R0 * np.cos(ang)).astype(int), 0, W - 1); y = np.clip(np.round(c[1] + R0 * np.sin(ang)).astype(int), 0, H - 1)
        return float((T[y, x] > 0.3).mean())
    sc = max(rmean, 1.0)
    return np.array([float(Dm.max()), dm / (np.pi * max(rd, 3.0) ** 2), big, s2 / max(s1, 1.0), s1 / (np.pi * max(rd, 3.0) ** 2),
                     np.hypot(dcx - c[0], dcy - c[1]) / sc, np.hypot(tcx - c[0], tcy - c[1]) / sc, a1, a2,
                     rmean / max(rd, 3.0), rstd / sc, cover(2 * max(rd, 3.0)), cover(rmean),
                     float((T > 0.5).mean()), float(Dm[int(np.clip(c[1], 0, H - 1)), int(np.clip(c[0], 0, W - 1))]),
                     np.hypot(c[0] - W / 2, c[1] - H / 2) / sc], np.float32)


if __name__ == "__main__":
    D = pickle.load(open(sys.argv[1], "rb")); z = np.load(sys.argv[2]); ix = {u: i for i, u in enumerate(z["uids"])}
    T, Dd = z["tube"], z["disc"]
    for d in D:
        i = ix[d["uid"]]
        cf = crop_features(T[i], Dd[i], d["c"], d["rd"])
        d["F"] = np.concatenate([d["F"], np.repeat(cf[None], len(d["F"]), 0)], 1).astype(np.float32) if len(d["F"]) else np.zeros((0, d["F"].shape[1] + NCF), np.float32)
    pickle.dump(D, open(sys.argv[3], "wb"))
    print("ok", len(D))
