#!/usr/bin/env python3
import json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
split = sys.argv[1] if len(sys.argv) > 1 else "val"
d = json.loads((HERE / f"stats_{split}.json").read_text()); T = np.array(d["tolerances_px"]); t8 = list(T).index(8)
STY = {"ours": ("#1f1f1e", "*"), "keypoint_rcnn": ("#2a78d6", "o"), "yolo_pose": ("#eb6834", "s"), "armseg": ("#1baf7a", "D"),
       "sleap": ("#eda100", "^"), "dlc": ("#e87ba4", "v"), "classical": ("#008300", "P")}
INK, MUTED, GRID, SURF = "#1f1f1e", "#6b6a63", "#e4e3dd", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold", "axes.titlesize": 10,
                     "figure.facecolor": SURF, "axes.facecolor": SURF})
fig, axs = plt.subplots(1, 3, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.15, 1]})
fig.subplots_adjust(left=0.05, right=0.985, top=0.8, bottom=0.12, wspace=0.3)
fig.suptitle(f"How the methods compare on the {'validation' if split == 'val' else 'test'} split ({d['crops']} crops, {d['groups']} groups)",
             x=0.05, ha="left", fontsize=12, fontweight="bold")
fig.text(0.05, 0.875, f"95% intervals: paired bootstrap over acquisition groups ({d['draws']} draws, the same draws for every method). "
         + ("Baselines were tuned on this split (35–100 experiments each), so their numbers here are optimistic." if split == "val" else ""),
         fontsize=8.5, color=MUTED)
ax = axs[0]
for m, e in d["methods"].items():
    if m == "classical": continue
    c, mk = STY[m]; f = np.array(e["f1"]); ci = np.array(e["f1_ci95"])
    ax.plot(T, f, color=c, lw=2.4 if m == "ours" else 1.6, marker=mk, ms=6 if m != "ours" else 10, zorder=3 if m == "ours" else 2)
    if m in ("ours", "yolo_pose"): ax.fill_between(T, ci[:, 0], ci[:, 1], color=c, alpha=0.12, lw=0)
ax.axvline(8, color=MUTED, lw=1, ls=(0, (2, 2))); ax.text(8.2, 0.885, "paper's tolerance", color=MUTED, fontsize=8)
ax.set_xlabel("Match tolerance: mean Chamfer distance (px, 512-px crop)"); ax.set_ylabel("F1")
ax.set_title("A  F1 against the match tolerance", loc="left"); ax.grid(color=GRID); ax.set_ylim(0.2, 0.92)
ax.text(0.98, 0.04, "bands: 95% CI for ours and YOLO26 pose\nclassical omitted (F1 0.56 at 8 px)", transform=ax.transAxes, ha="right", fontsize=7.5, color=MUTED)
ax = axs[1]
for m, e in d["methods"].items():
    if m in ("ours", "classical"): continue
    c, mk = STY[m]; df = np.array(e["diff_vs_ours"]); ci = np.array(e["diff_ci95"])
    ax.plot(T, df, color=c, lw=1.6, marker=mk, ms=6); ax.fill_between(T, ci[:, 0], ci[:, 1], color=c, alpha=0.10, lw=0)
    ax.text(T[-1] + 0.4, df[-1], e["label"], color=INK, fontsize=8, va="center")
ax.axhline(0, color=INK, lw=1.2); ax.text(2, 0.002, "ours", fontsize=8, color=INK, va="bottom")
ax.axvline(8, color=MUTED, lw=1, ls=(0, (2, 2)))
ax.set_xlim(1.5, 21); ax.set_xlabel("Match tolerance (px)"); ax.set_ylabel("F1 minus our F1")
ax.set_title("B  Difference from ours at each tolerance", loc="left"); ax.grid(color=GRID)
ax = axs[2]
ms = [m for m in d["methods"] if m not in ("ours", "classical")]
ms = sorted(ms, key=lambda m: d["methods"][m]["diff_vs_ours"][t8])
for y, m in enumerate(ms):
    e = d["methods"][m]; c, mk = STY[m]; lo, hi = e["diff_ci95"][t8]; x = e["diff_vs_ours"][t8]
    ax.plot([lo, hi], [y, y], color=c, lw=2.5, solid_capstyle="round"); ax.scatter([x], [y], color=c, marker=mk, s=60, zorder=3, edgecolor=SURF)
    wb, lw_, tie = e["groups_better_worse_tied_8px"]
    ax.text(0.05, y + 0.18, f"{x:+.3f}  [{lo:+.3f}, {hi:+.3f}]   p={e['p_two_sided'][t8]:.3f}, Holm {e['p_holm_8px']:.3f}   groups +{wb}/−{lw_}/={tie}",
            fontsize=7.5, color=INK, transform=ax.get_yaxis_transform() if False else ax.transData)
ax.axvline(0, color=INK, lw=1.2)
ax.set_yticks(range(len(ms)), [d["methods"][m]["label"] for m in ms]); ax.set_xlim(-0.04, 0.035); ax.set_ylim(-0.6, len(ms) - 0.2)
ax.text(0.0, -0.13, "Classical (no NN): \u22120.239 [\u22120.281, \u22120.199], off scale", transform=ax.transAxes, fontsize=7.5, color=MUTED)
ax.set_xlabel("F1 minus our F1 at 8 px (95% CI)"); ax.set_title("C  Paired differences at the paper's 8 px", loc="left"); ax.grid(axis="x", color=GRID)
out = HERE / f"stats_{split}.png"; fig.savefig(out, dpi=160); print(out)
