"""Val arms where YOLO-base is within 4 px and ours is 4-8 px: GT green, ours red, YOLO blue."""
import json, pickle
from run import *
from common import matched_pairs, gt_rows
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
arms = load_arms(); G = gt_rows(); idx, M = maps()
O = {u: [np.asarray(a["polyline"], float) for a in v] for u, v in arms.items()}
d = json.load(open("$CAMPAIGN/methods/yolo_pose/final/val_preds_base.json"))
Y = {u: [np.asarray(a, float) for a in d.get(u, [])] for u in G}
mo = {(u, j): (i, c) for u, i, j, c in matched_pairs(O)}; my = {(u, j): (i, c) for u, i, j, c in matched_pairs(Y)}
ks = [k for k in mo if k in my and mo[k][1] >= 4 and my[k][1] < 4]
rng = np.random.default_rng(1); pick = [ks[i] for i in rng.choice(len(ks), 16, replace=False)]
fig, axs = plt.subplots(4, 4, figsize=(24, 24))
for ax, (u, j) in zip(axs.ravel(), pick):
    img = np.asarray(Image.open(f"$CAMPAIGN/data/{G[u]['image']}").convert("RGB"))
    g = np.asarray(G[u]["arms_gt"][j]); o = O[u][mo[(u, j)][0]]; y = Y[u][my[(u, j)][0]]
    lo = np.minimum(g.min(0), o.min(0)) - 15; hi = np.maximum(g.max(0), o.max(0)) + 15
    ax.imshow(img); ax.imshow(np.asarray(M[idx[u], 1], np.float32), alpha=0.3, cmap="magma")
    ax.plot(g[:, 0], g[:, 1], "g-", lw=1.5); ax.plot(o[:, 0], o[:, 1], "r-", lw=1.2); ax.plot(y[:, 0], y[:, 1], "b.-", lw=1)
    ax.plot(*g[0], "go"); ax.plot(*o[0], "ro"); ax.plot(*y[0], "bo")
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(hi[1], lo[1]); ax.set_title(f"{u[-20:]} ours {mo[(u,j)][1]:.1f} yolo {my[(u,j)][1]:.1f}", fontsize=10)
plt.tight_layout(); plt.savefig(HERE / "viz/ours_bad_yolo_good.png", dpi=55)
