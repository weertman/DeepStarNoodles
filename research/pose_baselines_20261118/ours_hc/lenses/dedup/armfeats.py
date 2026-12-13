"""Per-arm features sampled from the cached Hydra fields along each traced polyline (no GT used).

feats(raw18, arm) -> dict.  Channels: 0 support, 1 centreline, 2 dx, 3 dy, 4 progress, 8 base, 9 tip, 10:18 embedding.
"""
import sys, pickle
import numpy as np, torch
from scipy.ndimage import map_coordinates

NUM = ["tip_score", "base_score", "length_px", "state_confidence", "steps",
       "cl_mean", "cl_min", "cl_q10", "sup_mean", "sup_min", "align", "prog_base", "prog_tip", "prog_mono",
       "tipheat", "baseheat", "emb_std", "emb_seed_dist", "emb_drift", "base_r", "tip_r"]


def prep(raw):
    raw = raw.float()
    act = torch.cat([torch.sigmoid(raw[0:2]), raw[2:4], torch.sigmoid(raw[4:5]), torch.sigmoid(raw[8:10])]).numpy()
    return act, raw[10:18].numpy()   # act: sup, cl, dx, dy, prog, base, tip


def samp(m, p):
    return map_coordinates(m, [p[:, 1], p[:, 0]], order=1, mode="nearest")


def feats(act, emb, arm, centre=(255.5, 255.5)):
    p = np.asarray(arm["polyline"], np.float64)
    cl, sup = samp(act[1], p), samp(act[0], p)
    t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    dx, dy = samp(act[2], p), samp(act[3], p)
    dn = np.sqrt(dx ** 2 + dy ** 2) + 1e-9
    align = np.abs((t[:, 0] * dx + t[:, 1] * dy) / dn).mean()
    pr = samp(act[4], p)
    E = np.stack([samp(emb[c], p) for c in range(emb.shape[0])], 1)
    n = len(p); h = max(n // 3, 1)
    return dict(
        tip_score=arm["tip_score"], base_score=arm["base_score"], length_px=arm["length_px"],
        state_confidence=arm["state_confidence"], steps=arm["steps"],
        cl_mean=cl.mean(), cl_min=cl.min(), cl_q10=np.quantile(cl, 0.1), sup_mean=sup.mean(), sup_min=sup.min(),
        align=align, prog_base=pr[0], prog_tip=pr[-1], prog_mono=float((np.diff(pr) >= -0.02).mean()) if n > 1 else 1.0,
        tipheat=samp(act[6], p[-1:])[0], baseheat=samp(act[5], p[:1])[0],
        emb_std=float(E.std(0).mean()), emb_seed_dist=float(np.linalg.norm(E.mean(0) - arm["identity"])),
        emb_drift=float(np.linalg.norm(E[:h].mean(0) - E[-h:].mean(0))),
        base_r=float(np.linalg.norm(p[0] - centre)), tip_r=float(np.linalg.norm(p[-1] - centre)),
    )


if __name__ == "__main__":
    sys.path.insert(0, "$CAMPAIGN/ours_hc")
    import hc
    split, name = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "nosup")
    raw = pickle.load(open(f"raw/{split}_{name}.pkl", "rb"))
    cache = hc.load_cache(split)
    out = {}
    for u, arms in raw.items():
        act, emb = prep(cache[u]["raw"])
        out[u] = [feats(act, emb, a) for a in arms]
    pickle.dump(out, open(f"raw/{split}_{name}_armfeats.pkl", "wb"))
