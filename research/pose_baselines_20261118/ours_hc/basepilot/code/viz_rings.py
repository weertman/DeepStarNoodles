"""Train crops: human arms (thin), human bases (red), fitted base ring (cyan), axis centre (yellow). Zoom on the disc."""
import json, sys, numpy as np, math
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
from geom import *
rows = [json.loads(l) for l in open(B / "data/train.jsonl")]
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
idx = rng.choice([i for i, r in enumerate(rows) if len(r["arms_raw"]) >= 6], 12, replace=False)
fig, axs = plt.subplots(3, 8, figsize=(32, 12))
for k, i in enumerate(idx):
    r = rows[i]; g = crop_geometry(r); im = np.asarray(Image.open(B / "data" / r["image"]).convert("RGB"))
    for z, ax in enumerate(axs.flat[2 * k:2 * k + 2]):
        ax.imshow(im)
        for a in g["arms"]: ax.plot(a[:, 0], a[:, 1], "-", lw=0.6 if z else 0.4, color="w", alpha=0.7)
        th = np.linspace(-np.pi, np.pi, 200); rr = curve_r(g["coef"], th)
        ax.plot(g["c"][0] + rr * np.cos(th), g["c"][1] + rr * np.sin(th), "c-", lw=0.8)
        ax.plot(g["bases"][:, 0], g["bases"][:, 1], "r.", ms=4 if z else 2)
        ax.plot(*g["c"], "y+", ms=8)
        for nm, col in (("butthole", "m"), ("mouth", "g"), ("madreporite", "b")):
            for p in r["landmarks"].get(nm, []): ax.plot(p[0], p[1], "x", color=col, ms=6)
        if z:
            R = max(40, 2.2 * np.median(np.linalg.norm(g["bases"] - g["c"], axis=1)))
            ax.set_xlim(g["c"][0] - R, g["c"][0] + R); ax.set_ylim(g["c"][1] + R, g["c"][1] - R)
        ax.set_title(f"{r['uid'][-18:]} n={len(g['arms'])} K={g['K']} res={1.4826*np.median(np.abs(g['res'])):.1f}", fontsize=8)
        ax.axis("off")
plt.tight_layout(); plt.savefig(f"../figs/rings_train_{sys.argv[1] if len(sys.argv)>1 else 0}.png", dpi=70)
