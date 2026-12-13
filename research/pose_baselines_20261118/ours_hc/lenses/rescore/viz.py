import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, torch
from common import *
T = load("val", "nodup"); R = {r["uid"]: r for r in hc.ROWS}; C = {c["uid"]: c for c in T["crops"]}
for uid in sys.argv[1:]:
    c = C[uid]; r = R[uid]; x = torch.load(f"{hc.SPLITS['val'][1]}/{uid}.pt")["x"].float().numpy()
    img = np.transpose(x, (1, 2, 0)); img = (img - img.min()) / (img.max() - img.min())
    pre = builtin_keep(c["arms"]); idx = np.nonzero(pre)[0]
    mm = feats.greedy_match(c["C"][idx], 8)
    fig, ax = plt.subplots(1, 1, figsize=(9, 9)); ax.imshow(img)
    for g in r["arms_gt"]: g = np.asarray(g); ax.plot(g[:, 0], g[:, 1], "w-", lw=3, alpha=.8); ax.plot(*g[0], "wo")
    for k, i in enumerate(idx):
        p = np.asarray(c["arms"][i]["polyline"]); col = "lime" if mm[k] >= 0 else "red"
        ax.plot(p[:, 0], p[:, 1], "-", color=col, lw=1.2); ax.plot(*p[0], "o", color=col, ms=3)
        ax.text(*p[-1], f"{i}:{c['C'][i].min():.1f}", color=col, fontsize=7)
    ax.set_title(uid); ax.axis("off"); fig.savefig(f"{L}/viz/{uid}.png", dpi=80, bbox_inches="tight"); plt.close(fig)
