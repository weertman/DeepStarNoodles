"""H30 diagnostic: GT arms with no WIDE candidate within 16 px: what do the maps show at them?   diag_recall.py RUN CACHE"""
import sys, pickle, numpy as np, torch
sys.path[:0] = ["$CAMPAIGN/ours_hc",
                "$CAMPAIGN/ours_hc/stage2"]
import hc
from s1fit import ev
from pathlib import Path
run, cache = Path(sys.argv[1]), Path(sys.argv[2])
V = pickle.load(open(run / "val_cands.pkl", "rb"))
sg = lambda v: 1 / (1 + np.exp(-v))
rows = {r["uid"]: r for r in hc.rows("val")}
recs = []
for u, r in rows.items():
    G = [np.asarray(g, float) for g in r["arms_gt"]]
    if not G: continue
    A = [np.asarray(a["polyline"], float) for a in V[u]["arms"]]
    best = ev.cost(A, G).min(0) if A else np.full(len(G), 99.)
    raw = torch.load(cache / f"{u}.pt")["raw"].numpy()
    for j, g in enumerate(G):
        t = g[-1]; b = g[0]; L = np.linalg.norm(np.diff(g, axis=0), axis=1).sum()
        ty, tx = int(np.clip(round(t[1]), 0, 511)), int(np.clip(round(t[0]), 0, 511))
        tipw = sg(raw[9, max(0, ty - 4):ty + 5, max(0, tx - 4):tx + 5].max())
        xi = np.clip(np.rint(g[:, 0]).astype(int), 0, 511); yi = np.clip(np.rint(g[:, 1]).astype(int), 0, 511)
        sup = sg(raw[0, yi, xi]).mean(); cen = sg(raw[1, yi, xi]).mean()
        border = min(t[0], t[1], 511 - t[0], 511 - t[1])
        recs.append((best[j], tipw, sup, cen, L, border))
R = np.array(recs)
for name, m in (("matched<=8", R[:, 0] <= 8), ("8-16", (R[:, 0] > 8) & (R[:, 0] <= 16)), ("none<16", R[:, 0] > 16)):
    q = R[m]
    print(f"{name:11s} n {m.sum():5d} | tipmap@tip med {np.median(q[:,1]):.3f} frac<0.1 {(q[:,1]<0.1).mean():.2f} | sup {np.median(q[:,2]):.3f} "
          f"frac<0.5 {(q[:,2]<0.5).mean():.2f} | cen {np.median(q[:,3]):.3f} | len med {np.median(q[:,4]):.0f} | tip border<10 {(q[:,5]<10).mean():.2f}")
