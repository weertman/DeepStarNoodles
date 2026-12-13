#!/usr/bin/env python3
"""Base-version comparison on the test split: accuracy, tolerance curves, speed vs accuracy, size."""
import json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = Path(__file__).resolve().parents[1]
S = json.loads((B / "viz/stats_test.json").read_text()); T = np.array(S["tolerances_px"]); t8 = list(T).index(8)
# speed: crops/s on one RTX A5000 (bench/SUMMARY.md), batch 1 and best batch; peak GPU memory MiB (nvidia-smi)
SPEED = {"ours": (56.44, 57.30, 995), "ours_ref": (7.41, 14.29, 4859), "yolo_pose": (51.02, 75.76, 2521), "keypoint_rcnn": (21.95, 27.73, 4213),
         "sleap": (4.97, 7.85, 11117), "dlc": (8.94, 52.13, 5383), "armseg": (38.60, 38.60, 3165), "classical": (0.15, 0.32, 0)}
CX = {m: json.loads((B / f"complexity/{m}_base.json").read_text()) for m in ["yolo_pose", "keypoint_rcnn", "sleap", "dlc", "armseg", "classical"]}
PARAMS = {m: (CX[m].get("params_total") or 0) for m in CX}; PARAMS["ours"] = 91078065
GFL = {m: (CX[m].get("gflops_per_crop") or 0) for m in CX}; GFL["ours"] = 259.33
STY = {"ours": ("#1f1f1e", "*"), "keypoint_rcnn": ("#2a78d6", "o"), "yolo_pose": ("#eb6834", "s"), "armseg": ("#1baf7a", "D"),
       "sleap": ("#eda100", "^"), "dlc": ("#e87ba4", "v"), "classical": ("#008300", "P")}
LAB = {m: e["label"] for m, e in S["methods"].items()}; LAB["ours"] = "Ours (DeepStarNoodles)"
INK, MUTED, GRID, SURF = "#1f1f1e", "#6b6a63", "#e4e3dd", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titleweight": "bold", "axes.titlesize": 10, "figure.facecolor": SURF, "axes.facecolor": SURF})
fig = plt.figure(figsize=(14, 10)); gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.28, left=0.16, right=0.97, top=0.88, bottom=0.07)
fig.suptitle("Arm tracing: DeepStarNoodles against existing methods, one trained model and one pass per crop", x=0.16, ha="left", fontsize=12, fontweight="bold")
fig.text(0.16, 0.915, f"Test split: {S['crops']} crops, {S['groups']} acquisition groups, 5,685 arms. 95% intervals from a paired bootstrap over groups. "
         "Baselines tuned on validation (39–134 experiments each).", fontsize=8.5, color=MUTED)
order = sorted(S["methods"], key=lambda m: S["methods"][m]["f1"][t8])
# A: test F1 with CI
ax = fig.add_subplot(gs[0, 0])
for y, m in enumerate(order):
    e = S["methods"][m]; c, mk = STY[m]; lo, hi = e["f1_ci95"][t8]
    ax.plot([lo, hi], [y, y], color=c, lw=2.5, solid_capstyle="round"); ax.scatter(e["f1"][t8], y, color=c, marker=mk, s=110 if m == "ours" else 55, zorder=3, edgecolor=SURF)
    txt = f"{e['f1'][t8]:.3f}" + ("" if m == "ours" else f"   Δ {e['diff_vs_ours'][t8]:+.3f} [{e['diff_ci95'][t8][0]:+.3f}, {e['diff_ci95'][t8][1]:+.3f}], Holm p {e['p_holm_8px']:.2f}")
    ax.text(hi + 0.006, y, txt, va="center", fontsize=7.5, color=INK)
ax.axvline(S["methods"]["ours"]["f1"][t8], color=INK, lw=1, ls=(0, (3, 3)))
ax.set_yticks(range(len(order)), [LAB[m] for m in order]); ax.set_xlim(0.45, 1.02); ax.set_xlabel("Test F1 (Chamfer ≤ 8 px)")
ax.set_title("A  Accuracy on the test split", loc="left"); ax.grid(axis="x", color=GRID)
# B: F1 vs tolerance
ax = fig.add_subplot(gs[0, 1])
for m in order:
    if m == "classical": continue
    c, mk = STY[m]; ax.plot(T, S["methods"][m]["f1"], color=c, marker=mk, lw=2.4 if m == "ours" else 1.4, ms=9 if m == "ours" else 5, label=LAB[m], zorder=3 if m == "ours" else 2)
ax.axvline(8, color=MUTED, lw=1, ls=(0, (2, 2))); ax.set_xlabel("Match tolerance (mean Chamfer distance, px in the 512-px crop)"); ax.set_ylabel("Test F1")
ax.set_title("B  F1 against the match tolerance", loc="left"); ax.grid(color=GRID); ax.legend(frameon=False, fontsize=7.5, loc="lower right")
ax.text(0.02, 0.96, "classical omitted (0.53 at 8 px)", transform=ax.transAxes, fontsize=7.5, color=MUTED, va="top")
# C: speed vs accuracy
ax = fig.add_subplot(gs[1, 0])
OFF = {"ours": (-30, 14), "keypoint_rcnn": (-40, 12), "yolo_pose": (6, 6), "dlc": (6, -12), "armseg": (-70, -14), "sleap": (8, -4)}
for m in order:
    if m == "classical": continue
    c, mk = STY[m]; f = S["methods"][m]["f1"][t8]; b1, best, _ = SPEED[m]; size = 30 + 0.35 * GFL.get(m, 0)
    ax.scatter(best, f, s=size, color=c, marker=mk, edgecolor=SURF, linewidth=1.2, zorder=3, alpha=0.85)
    ax.annotate(LAB[m] if m != "ours" else "Ours, optimized package", (best, f), xytext=OFF[m], textcoords="offset points", fontsize=7.5, color=INK)
fr = S["methods"]["ours"]["f1"][t8]; ax.scatter(SPEED["ours_ref"][1], fr, s=30 + 0.35 * 259, facecolor="none", edgecolor=INK, marker="*", zorder=3)
ax.annotate("Ours, reference code (fp32)", (SPEED["ours_ref"][1], fr), xytext=(-60, -16), textcoords="offset points", fontsize=7.5, color=MUTED)
ax.plot([SPEED["ours_ref"][1], SPEED["ours"][1]], [fr, fr], color=MUTED, lw=0.8, ls=(0, (2, 2)))
ax.set_xscale("log"); ax.set_xlim(4, 150); ax.set_ylim(0.76, 0.83); ax.set_xlabel("Crops per second, best batch size, one RTX A5000 (log)"); ax.set_ylabel("Test F1")
ax.set_title("C  Speed against accuracy (point area: GFLOPs per crop)", loc="left"); ax.grid(color=GRID, which="both", lw=0.6)
ax.text(0.98, 0.04, "classical omitted: F1 0.53 at 0.3 crops/s on 7.65 CPUs", transform=ax.transAxes, ha="right", fontsize=7.5, color=MUTED)
# D: size and compute table
ax = fig.add_subplot(gs[1, 1]); ax.axis("off")
rows = [["Method", "Params (M)", "GFLOPs", "Crops/s b1 / best", "GPU MiB", "Test P / R"]]
for m in reversed(order):
    e = S["methods"][m]; b1, best, mem = SPEED[m]
    rows.append([LAB[m].replace(" (DeepStarNoodles)", ""), f"{PARAMS.get(m, 0) / 1e6:.1f}" if PARAMS.get(m) else "0 (trees)", f"{GFL.get(m, 0):.0f}" if GFL.get(m) else "n/a",
                 f"{b1:.1f} / {best:.1f}", f"{mem:,}" if mem else "CPU", f"{e['precision_8px']:.3f} / {e['recall_8px']:.3f}"])
tb = ax.table(cellText=rows[1:], colLabels=rows[0], loc="upper left", cellLoc="left", colLoc="left", colWidths=[0.24, 0.13, 0.14, 0.19, 0.11, 0.19])
tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.6)
for (r, c), cell in tb.get_celld().items():
    cell.set_edgecolor(GRID); cell.set_facecolor(SURF)
    if r == 0: cell.set_text_props(fontweight="bold")
ax.set_title("D  Size, compute, speed and memory of each base version", loc="left")
ax.text(0, 0.02, "Ours: optimized package (fp16 Hydra, compiled, graph-captured tracer),\nsame weights and test F1 as the reference code. GFLOPs per crop: PyTorch ops\nin predict() (ours: eager count). GPU MiB: nvidia-smi peak while predicting.", transform=ax.transAxes, fontsize=7, color=MUTED)
out = B / "viz" / "final_comparison_test.png"; fig.savefig(out, dpi=160); print(out)
