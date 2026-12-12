#!/usr/bin/env python3
"""Draw the baseline campaign's validation results so far (re-run any time)."""
import json, re, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = Path(__file__).resolve().parents[1]
METHODS = [  # key, label, colour (validated categorical slots 1-6), marker
    ("keypoint_rcnn", "Keypoint R-CNN", "#2a78d6", "o"),
    ("yolo_pose", "YOLO26 pose", "#eb6834", "s"),
    ("armseg", "Arm instance seg.", "#1baf7a", "D"),
    ("sleap", "SLEAP", "#eda100", "^"),
    ("dlc", "DeepLabCut 3", "#e87ba4", "v"),
    ("classical", "Classical (no NN)", "#008300", "P"),
]
INK, MUTED, GRID, SURF = "#1f1f1e", "#6b6a63", "#e4e3dd", "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF})

def load(key):
    rows = [json.loads(l) for l in open(B / "methods" / key / "results.jsonl") if l.strip()]
    diag = re.compile(r"DIAG|oracle|ground[- ]truth|GT[- ]anchor|ceiling", re.I)   # oracle diagnostics, not candidates
    rows = [r for r in rows if isinstance(r.get("val"), dict) and r["val"].get("f1") is not None
            and not diag.search(r.get("exp_id", "") + " " + str(r.get("description", "")))]
    best = json.loads((B / "methods" / key / "best.json").read_text())
    bid = best.get("exp_id")
    bv = next((r["val"] for r in rows if r.get("exp_id") == bid), None) or best.get("val") or max(rows, key=lambda r: r["val"]["f1"])["val"]
    return rows, bv, bid

def by_arm(v):
    d = v.get("f1_by_arm_count") or v.get("by_arm_count") or {}
    out = {}
    for k in ("3-7", "8-12", "13+"):
        x = d.get(k)
        out[k] = x.get("f1") if isinstance(x, dict) else x
    return out

ours = json.loads((B / "anchor" / "ours_val_metrics.json").read_text())
ours_arm = {k: v["f1"] for k, v in ours["by_arm_count"].items()}
data = {k: load(k) for k, *_ in METHODS}

fig = plt.figure(figsize=(13, 9.2))
gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.24, left=0.13, right=0.97, top=0.9, bottom=0.07)
fig.suptitle("Existing methods hill-climbed against DeepStarNoodles: validation split, 478 crops, 4,801 arms",
             x=0.13, ha="left", fontsize=12, fontweight="bold", color=INK)
fig.text(0.13, 0.935, f"Interim results, {time.strftime('%Y-%m-%d %H:%M')} PST. Match: Chamfer ≤ 8 px, one to one. Test split not yet scored; speed not yet measured.",
         ha="left", fontsize=9, color=MUTED)

# A: best F1 per method
ax = fig.add_subplot(gs[0, 0])
order = sorted(METHODS, key=lambda m: data[m[0]][1]["f1"])
ys = np.arange(len(order) + 1)
vals = [data[k][1]["f1"] for k, *_ in order] + [ours["f1"]]
labels = [l for _, l, *_ in order] + ["DeepStarNoodles (ours)"]
cols = [c for _, _, c, _ in order] + [INK]
ax.barh(ys, vals, height=0.62, color=cols, edgecolor=SURF, linewidth=2)
for y, v in zip(ys, vals):
    ax.text(v + 0.004, y, f"{v:.3f}", va="center", fontsize=9, color=INK)
ax.set_yticks(ys, labels); ax.set_xlim(0, 0.9); ax.axvline(ours["f1"], color=INK, lw=1, ls=(0, (3, 3)))
ax.set_xlabel("Validation F1 (best configuration of each method)"); ax.set_title("A  Best validation F1", loc="left")
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)

# B: hill-climb trajectories
ax = fig.add_subplot(gs[0, 1])
for k, lab, c, mk in METHODS:
    rows, bv, _ = data[k]
    f = np.array([r["val"]["f1"] for r in rows]); x = np.arange(1, len(f) + 1)
    ax.scatter(x, f, s=10, color=c, alpha=0.35, marker=mk, linewidths=0)
    ax.step(x, np.maximum.accumulate(f), where="post", color=c, lw=2)
    ax.text(len(f) + 1.5, np.maximum.accumulate(f)[-1], lab, color=INK, fontsize=8, va="center")
ax.axhline(ours["f1"], color=INK, lw=1, ls=(0, (3, 3))); ax.text(1, ours["f1"] + 0.004, f"ours {ours['f1']:.3f}", fontsize=8, color=INK)
ax.set_ylim(0.70, 0.815); ax.set_xlim(0, max(len(d[0]) for d in data.values()) + 22)
cl = max(r["val"]["f1"] for r in data["classical"][0])
ax.text(0.99, 0.02, f"Classical stays below the axis (best {cl:.3f})", transform=ax.transAxes, ha="right", fontsize=8, color=MUTED)
ax.set_xlabel("Experiment number (in order run)"); ax.set_ylabel("Validation F1")
ax.set_title("B  Hill-climb: every experiment (dots) and best so far (line)", loc="left"); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)

# C: precision vs recall
ax = fig.add_subplot(gs[1, 0])
r_ = np.linspace(0.5, 0.95, 200)
for f in (0.76, 0.78, 0.80, 0.82):
    p = f * r_ / (2 * r_ - f); ok = (p > 0) & (p <= 1)
    ax.plot(r_[ok], p[ok], color=GRID, lw=1)
    rx = f * 0.875 / (2 * 0.875 - f)          # recall where the iso-curve meets precision 0.875
    if 0.70 < rx < 0.92:
        ax.text(rx, 0.876, f"F1 {f:.2f}", fontsize=7, color=MUTED, ha="center", va="bottom")
for k, lab, c, mk in METHODS:
    if k == "classical":
        continue
    v = data[k][1]
    ax.scatter(v["recall"], v["precision"], s=70, color=c, marker=mk, edgecolor=SURF, linewidth=1.5, zorder=3)
    dy = {"keypoint_rcnn": 8, "armseg": -12, "sleap": -12, "yolo_pose": 6, "dlc": 6}.get(k, 4)
    ax.annotate(lab, (v["recall"], v["precision"]), xytext=(7, dy), textcoords="offset points", fontsize=8, color=INK)
ax.scatter(ours["recall"], ours["precision"], s=120, color=INK, marker="*", zorder=4)
ax.annotate("ours", (ours["recall"], ours["precision"]), xytext=(6, -10), textcoords="offset points", fontsize=8, color=INK, fontweight="bold")
ax.set_xlim(0.70, 0.92); ax.set_ylim(0.76, 0.88); ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("C  Precision and recall of each best configuration (classical off scale)", loc="left"); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)

# D: F1 by arm count
ax = fig.add_subplot(gs[1, 1])
groups = ["3-7", "8-12", "13+"]; xs = np.arange(3)
allm = [(k, lab, c, mk) for k, lab, c, mk in METHODS if k != "classical"]
off = np.linspace(-0.3, 0.3, len(allm) + 1)
for i, (k, lab, c, mk) in enumerate(allm):
    a = by_arm(data[k][1])
    ax.scatter(xs + off[i], [a[g] for g in groups], s=46, color=c, marker=mk, edgecolor=SURF, linewidth=1.2, label=lab, zorder=3)
ax.scatter(xs + off[-1], [ours_arm[g] for g in groups], s=110, color=INK, marker="*", label="ours", zorder=4)
ax.set_xticks(xs, ["3–7 arms", "8–12 arms", "13+ arms"]); ax.set_ylabel("Validation F1")
ax.set_title("D  F1 by number of annotated arms in the crop", loc="left"); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
out = B / "viz" / "progress.png"
fig.savefig(out, dpi=160); print(out)
