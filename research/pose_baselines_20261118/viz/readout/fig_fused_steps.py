#!/usr/bin/env python3
"""Figure: how the fused network traces arms, one frame of each health-confirmed clip.

    python fig_fused_steps.py [--flip flip_i2_00680] [--sleepy sleepy_t04A_00000]

Reads the E22 internals dumped by ours_hc/readout/dump_internals.py (one npz per crop).
Panels per clip: (a) crop, (b) four of the 18 dense maps, (c) anchor heat map with the 64 proposal seeds,
(d) initial curves (colour = proposal heat, the only score the network has at that stage),
(e) curves after the two refiner steps (colour = final score), (f) the network's output arms
(score >= tau, then 5-px Chamfer NMS; colour = final score).
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.gridspec import GridSpecFromSubplotSpec
from PIL import Image

HERE = Path(__file__).resolve().parent
B = HERE.parents[1]
INT = B / "ours_hc/readout/internals"
INK = "#1f1f1d"
SCORE_CMAP, SCORE_MAX = plt.get_cmap("viridis"), 0.8
MAP_CMAP = plt.get_cmap("gray")
MAP_NORM = matplotlib.colors.PowerNorm(0.5, 0, 1)   # sqrt scale so the weak tip / base / anchor peaks stay visible

ap = argparse.ArgumentParser()
ap.add_argument("--flip", default="flip_i2_00680"); ap.add_argument("--sleepy", default="sleepy_t04A_00000")
ap.add_argument("--out", default=str(HERE / "fused_steps.png"))
a = ap.parse_args()

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK})


def load(uid):
    clip = uid.rsplit("_", 1)[0]
    z = np.load(INT / clip / f"{uid}.npz")
    img = np.asarray(Image.open(str(z["image_path"])).convert("RGB")).astype(np.float32) / 255
    return z, img


def dim(img, f=0.45):
    g = img.mean(2, keepdims=True)
    return np.repeat(g, 3, 2) * f


def show(ax, im, **kw):
    ax.imshow(im, extent=(0, 512, 512, 0), interpolation="bilinear", **kw)
    ax.set_xlim(0, 512); ax.set_ylim(512, 0); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def curves(ax, cs, vals, lw=1.3, alpha=1.0):
    o = np.argsort(vals)                      # high scores drawn last (on top)
    lc = LineCollection([cs[i] for i in o], colors=SCORE_CMAP(np.clip(np.asarray(vals)[o] / SCORE_MAX, 0, 1)),
                        linewidths=lw, alpha=alpha, capstyle="round")
    ax.add_collection(lc)


rows = [a.flip, a.sleepy]
fig = plt.figure(figsize=(14.2, 5.35), dpi=200)
gs = fig.add_gridspec(2, 7, width_ratios=[1, 1, 1, 1, 1, 1, 0.07], wspace=0.06, hspace=0.16,
                      left=0.045, right=0.955, top=0.92, bottom=0.03)
TITLES = ["Crop", "Dense maps (4 of 18)", "Anchor heat + 64 seeds", "Initial curves", "After 2 refiner steps", "Output arms"]
for r, uid in enumerate(rows):
    z, img = load(uid)
    act, names = z["dense_act"].astype(np.float32), list(z["dense_names"])
    xy, pt, ph = z["prop_xy"], z["prop_type"], z["prop_heat"]
    C, sc, keep = z["curves"], z["score"], z["keep"]
    n_above, n_keep = int(z["above_tau"].sum()), int(keep.sum())
    # (a) crop
    ax = fig.add_subplot(gs[r, 0]); show(ax, img)
    ax.set_ylabel("flip clip" if r == 0 else "sleepy clip", fontsize=9)
    ax.text(6, 500, uid.rsplit("_", 1)[1], color="white", fontsize=6.5, va="bottom")
    # (b) four dense maps
    sub = GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[r, 1], wspace=0.03, hspace=0.03)
    for k, (nm, lab) in enumerate([("support", "support"), ("centreline", "centreline"), ("arm_tip", "arm tip"), ("arm_base", "arm base")]):
        bx = fig.add_subplot(sub[k // 2, k % 2]); show(bx, act[names.index(nm)], cmap=MAP_CMAP, norm=MAP_NORM)
        bx.text(8, 22, lab, color="white", fontsize=6.5, va="top")
        if r == 0 and k == 0:
            bx.set_title(TITLES[1], loc="left", fontsize=8.5, color=INK, pad=3, x=0.0)
    # (c) anchor heat with seeds (circles = anchor peaks, triangles = tip peaks; colour = heat at the seed)
    ax = fig.add_subplot(gs[r, 2]); show(ax, z["anchor_heat"].astype(np.float32), cmap=MAP_CMAP, norm=MAP_NORM)
    for typ, mk in ((0, "o"), (1, "^")):
        m = pt == typ
        ax.scatter(xy[m, 0], xy[m, 1], c=ph[m], cmap=SCORE_CMAP, vmin=0, vmax=SCORE_MAX, s=22, marker=mk,
                   edgecolors="white", linewidths=0.5)
    # (d) initial curves, colour = proposal heat
    ax = fig.add_subplot(gs[r, 3]); show(ax, dim(img)); curves(ax, C[0], ph, lw=1.0)
    # (e) after refiner 2, colour = final score
    ax = fig.add_subplot(gs[r, 4]); show(ax, dim(img)); curves(ax, C[2], sc, lw=1.0)
    ax.text(6, 500, f"{n_above} of 64 ≥ τ", color="white", fontsize=6.5, va="bottom")
    # (f) output arms
    ax = fig.add_subplot(gs[r, 5]); show(ax, dim(img, 0.7)); curves(ax, C[2][keep], sc[keep], lw=2.0)
    ax.scatter(C[2][keep][:, -1, 0], C[2][keep][:, -1, 1], s=7, c="white", zorder=5, linewidths=0)
    ax.text(6, 500, f"{n_keep} arms after NMS", color="white", fontsize=6.5, va="bottom")
# titles on the first row (skip panel b, titled on its first sub-map)
letters = "abcdef"
for c in range(6):
    pos = gs[0, c].get_position(fig)
    fig.text(pos.x0, 0.955, letters[c], fontsize=10.5, fontweight="bold", color=INK, va="bottom")
    fig.text(pos.x0 + 0.012, 0.955, TITLES[c], fontsize=8, color=INK, va="bottom")
# remove the duplicate title set on panel b's first sub-map
for ax in fig.axes:
    if ax.get_title(loc="left") == TITLES[1]:
        ax.set_title("", loc="left")
# colour bars: map value (rows' maps) and score
cax = fig.add_subplot(gs[0, 6]); cb = fig.colorbar(matplotlib.cm.ScalarMappable(MAP_NORM, MAP_CMAP), cax=cax)
cb.set_label("b, c: map value (sqrt scale)", fontsize=7.5); cb.set_ticks([0, 0.1, 0.25, 0.5, 1]); cb.ax.tick_params(labelsize=6.5)
cax = fig.add_subplot(gs[1, 6]); cb = fig.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(0, SCORE_MAX), SCORE_CMAP), cax=cax)
cb.set_label("d–f: score (d: seed heat)", fontsize=7.5); cb.ax.tick_params(labelsize=6.5)
cb.ax.axhline(0.25, color="white", lw=1.2); cb.ax.text(-0.5, 0.25, "τ", transform=cb.ax.get_yaxis_transform(), va="center", ha="right", fontsize=8)
fig.text(0.5, 0.008, "c: ● anchor-heat seed   ▲ tip-heat seed", ha="center", fontsize=6.8, color="#55554f")
fig.savefig(a.out, facecolor="white")
fig.savefig(Path(a.out).with_suffix(".pdf"), facecolor="white")
print(a.out)
