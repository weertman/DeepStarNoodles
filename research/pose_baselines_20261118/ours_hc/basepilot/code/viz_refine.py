"""Train crops with the largest ring-refinement moves: zoom on the disc; Hydra base heat (magma), human arms (white),
human bases (red dots), refined bases (cyan crosses), fitted ring (cyan line)."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
from geom import B, crop_geometry, curve_r
H = [json.loads(l) for l in open(B / "data/train.jsonl")]; R = [json.loads(l) for l in open("../labels/train_ring.jsonl")]
M = np.load("../hydra_maps/train_u8.npy", mmap_mode="r")
mv = []
for i, (h, r) in enumerate(zip(H, R)):
    d = [np.linalg.norm(np.array(a[0]) - np.array(b[0])) for a, b in zip(h["arms_raw"], r["arms_raw"])]
    mv.append(max(d) if d else 0)
mv = np.array(mv); rng = np.random.default_rng(1)
pick = list(rng.choice(np.where(mv > 4)[0], 6, replace=False)) + list(rng.choice(np.where((mv > 1.5) & (mv < 4))[0], 6, replace=False))
fig, axs = plt.subplots(2, 6, figsize=(30, 10))
for ax, i in zip(axs.flat, pick):
    h, r = H[i], R[i]; g = crop_geometry(h); im = np.asarray(Image.open(B / "data" / h["image"]).convert("RGB")).astype(float) / 255
    heat = M[i, 2] / 255.0
    ax.imshow(im); ax.imshow(heat, cmap="magma", alpha=np.clip(heat * 1.5, 0, 0.7))
    for a in h["arms_raw"]: a = np.array(a); ax.plot(a[:, 0], a[:, 1], "w-", lw=0.6, alpha=0.6)
    th = np.linspace(-np.pi, np.pi, 200); rr = curve_r(g["coef"], th); ax.plot(g["c"][0] + rr * np.cos(th), g["c"][1] + rr * np.sin(th), "c-", lw=0.6)
    hb = np.array([a[0] for a in h["arms_raw"]]); rb = np.array([a[0] for a in r["arms_raw"]])
    ax.plot(hb[:, 0], hb[:, 1], "o", mfc="none", mec="r", ms=7, mew=1.2); ax.plot(rb[:, 0], rb[:, 1], "x", color="c", ms=7, mew=1.5)
    Rz = max(30, 2.0 * np.median(np.linalg.norm(hb - g["c"], axis=1)))
    ax.set_xlim(g["c"][0] - Rz, g["c"][0] + Rz); ax.set_ylim(g["c"][1] + Rz, g["c"][1] - Rz)
    ax.set_title(f"{h['uid'][-22:]}  n={len(hb)}  max move {mv[i]:.1f}px", fontsize=10); ax.axis("off")
plt.tight_layout(); plt.savefig("../figs/refine_examples.png", dpi=60)
