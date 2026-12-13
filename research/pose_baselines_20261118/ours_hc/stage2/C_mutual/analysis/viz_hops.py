"""Plot hop cases (FN GT arm whose every tip walker ends closer to another GT arm). usage: viz_hops.py RUN OUT.png"""
import sys, json, pickle
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
S2 = "$CAMPAIGN/ours_hc/stage2"
sys.path.insert(0, S2)
from s1fit import ev
import hc
run, outp = sys.argv[1], sys.argv[2]
rows = {r["uid"]: r for r in hc.rows("val")}
P = json.load(open(f"{run}/val_preds.json")); Cd = pickle.load(open(f"{run}/val_cands.pkl", "rb")); G = ev.gt("val")
cases = []
for u, g in G.items():
    preds = [np.asarray(p, float) for p in P.get(u, []) if len(p) >= 2]
    C = ev.cost(preds, g); mg = set(); ud = set()
    for f in (np.argsort(C, axis=None, kind="stable") if C.size else []):
        i, j = divmod(int(f), C.shape[1])
        if C[i, j] > 8: break
        if i in ud or j in mg: continue
        ud.add(i); mg.add(j)
    cand = [np.asarray(a["polyline"], float) for a in Cd[u]["arms"]]
    if not cand: continue
    Cc = ev.cost(cand, g)
    for j, gj in enumerate(g):
        if j in mg: continue
        starts = [i for i, c in enumerate(cand) if np.linalg.norm(c[-1] - gj[-1]) <= 10]
        if not starts or min(Cc[i, j] for i in starts) <= 8: continue
        if all(len(g) > 1 and Cc[i].argmin() != j for i in starts):
            i = min(starts, key=lambda i: Cc[i].min()); cases.append((u, j, int(Cc[i].argmin()), cand[i], Cc[i, j]))
rng = np.random.default_rng(0); pick = rng.choice(len(cases), 12, replace=False)
fig, axs = plt.subplots(3, 4, figsize=(20, 15))
for ax, k in zip(axs.flat, pick):
    u, j, kk, path, c = cases[k]
    im = np.asarray(Image.open(hc.SPLITS["val"][0].parent / rows[u]["image"]).convert("RGB"))
    ax.imshow(im)
    for q, gq in enumerate(G[u]):
        col = "red" if q == j else ("cyan" if q == kk else "white")
        ax.plot(gq[:, 0], gq[:, 1], color=col, lw=1.5 if q in (j, kk) else 0.8)
        ax.plot(gq[-1, 0], gq[-1, 1], "o", color=col, ms=4)
    ax.plot(path[:, 0], path[:, 1], color="yellow", lw=1.5, ls="--")
    ax.plot(path[-1, 0], path[-1, 1], "x", color="yellow", ms=8)
    allp = np.concatenate([G[u][j], G[u][kk], path]); lo = allp.min(0) - 25; hi = allp.max(0) + 25
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(hi[1], lo[1]); ax.set_title(f"{u[-22:]} cost_j {c:.1f}", fontsize=8); ax.axis("off")
plt.tight_layout(); plt.savefig(outp, dpi=70)
print(len(cases))
