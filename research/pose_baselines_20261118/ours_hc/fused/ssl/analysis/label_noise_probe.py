"""Label-jitter probe (CPU, val only, no training / selection): smooth the human val polylines along arc length
(Gaussian, endpoints kept, reflect padding) and rescore a fixed set of model predictions with the paper matcher at 2-8 px.
If mild smoothing (that moves the GT by well under a pixel on average) raises F1@2-4, part of the small-tolerance
error is annotation jitter in the reference, not model error.  python label_noise_probe.py <preds.json> <out.json>"""
import sys, json, numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from scipy.ndimage import gaussian_filter1d
hc.rows = lambda split="val": hc.ROWS   # score against the (smoothed) in-memory val rows

def resample(p, step=1.0):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if d[-1] < 2 * step: return p, d[-1]
    s = np.arange(0, d[-1] + 1e-6, step)
    return np.stack([np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])], 1), d[-1]

def smooth(p, sig):
    q, L = resample(p)
    if sig <= 0 or len(q) < 5: return q
    a, b = q[0].copy(), q[-1].copy()
    out = np.stack([gaussian_filter1d(q[:, i], sig, mode="nearest") for i in range(2)], 1)
    # keep the endpoints where the annotator put them (blend back over 2 sigma)
    n = len(q); w = np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / (2 * sig), 0, 1)[:, None]
    return w * out + (1 - w) * q

def nn_dev(a, b):
    d = np.linalg.norm(a[:, None] - b[None], axis=2); return d.min(1)

pr = json.load(open(sys.argv[1])); pr = pr["predictions"] if isinstance(pr, dict) and "predictions" in pr else pr
if isinstance(pr, list): pr = {p["uid"]: p["arms"] for p in pr}
preds = {u: [np.asarray(a, float) for a in v] for u, v in pr.items()}
orig = [[np.asarray(g, float) for g in r["arms_gt"]] for r in hc.ROWS]
res = {}
for sig in (0, 1, 2, 3, 4, 6, 8):
    devs = []
    for r, gts in zip(hc.ROWS, orig):
        sm = [smooth(g, sig) for g in gts]
        r["arms_gt"] = [s.tolist() for s in sm]
        if sig: devs += [float(np.mean(nn_dev(resample(g)[0], s))) for g, s in zip(gts, sm)]
    sc = hc.score(preds, tols=(2, 3, 4, 5, 6, 8))
    res[f"sigma{sig}"] = {"gt_shift_mean_px": round(float(np.mean(devs)), 3) if devs else 0.0,
                          "gt_shift_p90_px": round(float(np.percentile(devs, 90)), 3) if devs else 0.0,
                          **{k: v for k, v in sc.items() if k.startswith("f1")}}
    print(sig, res[f"sigma{sig}"], flush=True)
for r, gts in zip(hc.ROWS, orig): r["arms_gt"] = [g.tolist() for g in gts]
json.dump(res, open(sys.argv[2], "w"), indent=1)
