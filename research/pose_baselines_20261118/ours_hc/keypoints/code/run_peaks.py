"""Peaks (threshold 0.02, then swept) of the Hydra and fused-network keypoint maps on val, several NMS radii and
sub-pixel refinements. Output ../cache/peaks.pkl: {(src, ch, nms, subpix): {uid: (n,3) x,y,score}}"""
import pickle, sys
from multiprocessing import Pool
sys.path.insert(0, "$CAMPAIGN/ours_hc/keypoints/code")
import kp
CFG = [(n, s) for n in (2, 3, 4, 6) for s in ("none",)] + [(n, s) for n in (3, 4, 6) for s in ("quad", "cent")]
def job(u):
    out = {}
    for src, fn in (("hydra", kp.hydra_maps), ("fused", kp.fused_maps)):
        M = fn(u)
        for ch, h in M.items():
            for n, s in CFG:
                out[(src, ch, n, s)] = kp.peaks(h, 0.02, n, s)
    return u, out
if __name__ == "__main__":
    with Pool(16) as p:
        res = p.map(job, kp.UIDS, chunksize=4)
    allp = {}
    for u, o in res:
        for k, v in o.items(): allp.setdefault(k, {})[u] = v
    pickle.dump(allp, open(kp.KP / "cache/peaks.pkl", "wb")); print("ok", len(allp))
