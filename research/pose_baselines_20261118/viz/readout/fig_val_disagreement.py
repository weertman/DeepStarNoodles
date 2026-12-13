#!/usr/bin/env python3
"""Internal analysis (not for publication): 12 VALIDATION crops where the four methods disagree most.

    python fig_val_disagreement.py

Per crop and method, arms are matched to the ground truth with the paper scorer (match_arms, 8 px).
Disagreement = (max - min per-crop F1 over the four methods) + 0.05 x (max - min arm count); at most one crop per
split group, crops with fewer than 3 GT arms skipped. GT arms grey, each method's arms in its own colour.
Writes val_disagreement.png and val_disagreement.json (the per-crop numbers of the chosen crops).
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from PIL import Image

HERE = Path(__file__).resolve().parent
B = HERE.parents[1]
for core in (Path("$DSN_REPO/CORE"), B / "core_snapshot"):
    if core.exists():
        sys.path.insert(0, str(core))
from deepstarnoodles.evaluate_decode import match_arms  # noqa: E402

INK = "#1f1f1d"
METHODS = [("ours", "Published", "anchor/ours_val.json", "anchor/ours_val_metrics.json", "#E69F00"),
           ("stage1", "Stage 1", "ours_hc/readout/val_preds_stage1.json", "ours_hc/readout/val_score_stage1.json", "#56B4E9"),
           ("fused", "Fused network", "ours_hc/readout/val_preds_fused_e22.json", "ours_hc/readout/val_score_fused_e22.json", "#009E73"),
           ("yolo_pose", "YOLO26s-pose", "methods/yolo_pose/final/val_preds_base.json", "methods/yolo_pose/final/val_metrics_base.json", "#CC79A7")]
GT_COL = "#d9d9d6"

rows = [json.loads(l) for l in open(B / "data/val.jsonl")]
preds = {m: json.load(open(B / p)) for m, _, p, _, _ in METHODS}
f1_all = {m: json.load(open(B / s))["f1"] for m, _, _, s, _ in METHODS}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0)
    r = tp / (tp + fn) if tp + fn else 1.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


res = []
for r in rows:
    gt = [np.asarray(g, np.float32) for g in r["arms_gt"]]
    d = {"uid": r["uid"], "group": r["split_group_id"], "source": r["source_family"], "n_gt": len(gt), "m": {}}
    for m, *_ in METHODS:
        dec = [np.asarray(x, np.float32).reshape(-1, 2) for x in preds[m][r["uid"]]]
        dec = [x for x in dec if len(x) >= 2]
        mm = match_arms(dec, gt, 8.0)
        p, rc, f = prf(mm["tp"], mm["fp"], mm["fn"])
        d["m"][m] = {"n": len(dec), "tp": mm["tp"], "fp": mm["fp"], "fn": mm["fn"], "p": p, "r": rc, "f1": f}
    f1s = [d["m"][m]["f1"] for m, *_ in METHODS]; ns = [d["m"][m]["n"] for m, *_ in METHODS]
    d["disagree"] = (max(f1s) - min(f1s)) + 0.05 * (max(ns) - min(ns))
    res.append(d)

chosen, groups = [], set()
for d in sorted(res, key=lambda d: -d["disagree"]):
    if d["n_gt"] < 3 or d["group"] in groups:
        continue
    chosen.append(d); groups.add(d["group"])
    if len(chosen) == 12:
        break
(HERE / "val_disagreement.json").write_text(json.dumps(chosen, indent=1))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": INK})
NR, NC = 6, 2
fig = plt.figure(figsize=(16, 13.6), dpi=170)
outer = fig.add_gridspec(1, 2, wspace=0.05, left=0.012, right=0.988, top=0.935, bottom=0.01)
for blk in range(NC):
    g = outer[blk].subgridspec(NR, 5, width_ratios=[0.2, 1, 1, 1, 1], wspace=0.04, hspace=0.2)
    for i in range(NR):
        d = chosen[blk * NR + i]
        r = next(x for x in rows if x["uid"] == d["uid"])
        img = np.asarray(Image.open(B / "data" / r["image"]).convert("L")).astype(np.float32) / 255 * 0.62
        lab = fig.add_subplot(g[i, 0]); lab.axis("off")
        lab.text(0.95, 0.5, f"{d['uid'].replace('task_', '').replace('_frame_', ' f')}\n{d['source']}\nGT {d['n_gt']} arms",
                 rotation=90, ha="right", va="center", fontsize=6.8, color=INK, transform=lab.transAxes)
        for j, (m, name, _, _, colr) in enumerate(METHODS):
            ax = fig.add_subplot(g[i, j + 1])
            ax.imshow(img, cmap="gray", vmin=0, vmax=1, extent=(0, 512, 512, 0))
            ax.add_collection(LineCollection([np.asarray(a) for a in r["arms_gt"]], colors=GT_COL, linewidths=3.4, alpha=0.75))
            arms = [np.asarray(a, float).reshape(-1, 2) for a in preds[m][d["uid"]]]
            ax.add_collection(LineCollection([a for a in arms if len(a) >= 2], colors=colr, linewidths=1.4))
            ax.set_xlim(0, 512); ax.set_ylim(512, 0); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            q = d["m"][m]
            ax.text(6, 506, f"P {q['p']:.2f}  R {q['r']:.2f}  n={q['n']}", color="white", fontsize=6.6, va="bottom",
                    bbox=dict(boxstyle="square,pad=0.15", fc="black", ec="none", alpha=0.55))
            if i == 0:
                ax.set_title(f"{name}\nval F1 {f1_all[m]:.3f}", fontsize=8.2, color=INK, pad=3)
# legend: GT grey + one line per method colour
hs = [plt.Line2D([], [], color=GT_COL, lw=3.4, alpha=0.75, label="ground truth")] + \
     [plt.Line2D([], [], color=c, lw=1.6, label=n) for _, n, _, _, c in METHODS]
fig.legend(handles=hs, loc="upper center", ncol=5, frameon=False, fontsize=8.2, bbox_to_anchor=(0.5, 0.995))
out = HERE / "val_disagreement.png"
fig.savefig(out, facecolor="white")
print(out, [d["uid"] for d in chosen])
