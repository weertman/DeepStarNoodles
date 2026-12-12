"""Render val crops: image + centreline map, GT (green), ours (red), arms_raw vertices (cyan)."""
import sys
from run import *
from common import matched_pairs, gt_rows
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
arms = load_arms(); G = gt_rows(); idx, M = maps()
preds = {u: [a["polyline"] for a in v] for u, v in arms.items()}
mp = matched_pairs(preds)
bad = sorted([m for m in mp if 4 < m[3] < 8], key=lambda m: -m[3])
rng = np.random.default_rng(0); pick = [bad[i] for i in rng.choice(len(bad), 12, replace=False)]
fig, axs = plt.subplots(3, 4, figsize=(24, 18))
for ax, (u, i, j, c) in zip(axs.ravel(), pick):
    img = np.asarray(Image.open(f"$CAMPAIGN/data/{G[u]['image']}").convert("RGB"))
    g = np.asarray(G[u]["arms_gt"][j]); d = np.asarray(preds[u][i]); rv = np.asarray(G[u]["arms_raw"][j])
    lo = np.minimum(g.min(0), d.min(0)) - 15; hi = np.maximum(g.max(0), d.max(0)) + 15
    ax.imshow(img); ax.imshow(np.asarray(M[idx[u], 1], np.float32), alpha=0.35, cmap="magma")
    ax.plot(g[:, 0], g[:, 1], "g-", lw=1.2); ax.plot(rv[:, 0], rv[:, 1], "c.", ms=4)
    ax.plot(d[:, 0], d[:, 1], "r-", lw=1.2); ax.plot(*d[0], "ro"); ax.plot(*g[0], "go")
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(hi[1], lo[1]); ax.set_title(f"{u} c={c:.2f}", fontsize=9)
plt.tight_layout(); plt.savefig(HERE / "viz/bad_pairs_4to8.png", dpi=60)
