"""Figures for REPORT.md (val only; dataset crops for internal analysis only)."""
import json, pickle, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0, "$CAMPAIGN/ours_hc/keypoints/code")
import kp
F = kp.KP / "figs"; RS = kp.KP / "results"
E = np.load(RS / "points_errors.npz"); P = json.load(open(RS / "points.json")); PR = json.load(open(RS / "propagate.json"))
CAP = json.load(open(RS / "cap_oracle.json")); LM = json.load(open(RS / "landmarks.json")); LE = np.load(RS / "landmark_errors.npz")
G = kp.gt()
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10})
COL = {"stage1": "#1f4e79", "published": "#6fa8dc", "fused_E22": "#c55a11", "yolo_pose": "#548235", "keypoint_rcnn": "#7f6000",
       "sleap": "#8e7cc3", "dlc": "#999999", "hydra_map_peaks": "#000000", "fused_map_peaks": "#e69138"}
LAB = {"stage1": "stage 1 (Hydra + tracer + learned decoding)", "published": "published Hydra + tracer", "fused_E22": "fused network E22",
       "yolo_pose": "YOLO26s-pose", "keypoint_rcnn": "Keypoint R-CNN", "sleap": "SLEAP", "dlc": "DLC",
       "hydra_map_peaks": "Hydra map peaks", "fused_map_peaks": "fused-network map peaks"}

# 1. paired end-point error CDF on 8-px matched arms + GT base crowding
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
x = np.linspace(0, 20, 201)
for k, end in enumerate(("base", "tip")):
    a = ax[k]
    for m in ("stage1", "published", "fused_E22", "yolo_pose", "keypoint_rcnn", "sleap", "dlc"):
        d = E[f"paired|{m}|{end}"]; a.plot(x, [(d <= t).mean() for t in x], color=COL[m], lw=1.6 if m in ("stage1", "fused_E22") else 1, label=LAB[m])
    nn = np.concatenate([G[u]["nn_" + end] for u in kp.UIDS]); nn = nn[np.isfinite(nn)]
    a.plot(x, [(nn <= t).mean() for t in x], color="k", ls="--", lw=1, label=f"GT: nearest other GT {end} (crowding)")
    for t in (4, 8): a.axvline(t, color="0.85", lw=0.8, zorder=0)
    a.set_xlabel(f"{end} error on arms matched at 8 px (px)"); a.set_ylabel("fraction of arms"); a.set_title(f"Arm {end}s"); a.set_ylim(0, 1)
ax[1].legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(F / "fig1_endpoint_error_cdf.png", dpi=150); plt.close(fig)

# 2. point-detection F1 vs radius
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for k, end in enumerate(("base", "tip")):
    a = ax[k]
    for name in ("hydra_map_peaks", "fused_map_peaks", "stage1_curve_end", "published_curve_end", "fused_E22_curve_end", "yolo_pose_curve_end", "keypoint_rcnn_curve_end", "sleap_curve_end", "dlc_curve_end"):
        m = name.replace("_curve_end", ""); r = P[end][name]["prf"]
        a.plot([2, 4, 6, 8], [r[str(t)]["f1"] for t in (2, 4, 6, 8)], marker="o" if "peaks" in name else ".", ls="-" if "peaks" not in name else "--", color=COL[m], label=LAB[m] + (" (curve end)" if "curve" in name else ""))
    a.set_xlabel("match radius (px), one-to-one"); a.set_ylabel("F1"); a.set_title(f"Arm {end}s as point detections"); a.set_ylim(0, 0.8); a.set_xticks([2, 4, 6, 8])
ax[0].legend(fontsize=7, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(F / "fig2_point_f1_vs_radius.png", dpi=150); plt.close(fig)

# 3. propagation: F1@4 vs cap on end error; fate of 8-not-4 pairs
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw=dict(width_ratios=[1.3, 1]))
a = ax[0]; caps = [0, 2, 4, 6, 8, 12]
for m, ls in (("stage1", "-"), ("fused_E22", "--")):
    base_f = PR["oracle"][m]["none"]["f1_4"]
    for w, c in (("base", "#1f4e79"), ("tip", "#c55a11"), ("both", "#000000")):
        a.plot(caps, [CAP[f"{m}|{w}|cap{X}"]["f1_4"] for X in caps], ls=ls, marker="o", ms=3, color=c, label=f"{LAB[m].split(' (')[0]}: {w}")
    a.axhline(base_f, color="0.6", ls=ls, lw=0.8)
a.set_xlabel("end error capped at X px on 8-px matched arms (0 = GT point)"); a.set_ylabel("arm F1 at 4 px"); a.set_title("Arm F1@4 if no end were more than X px off")
a.legend(fontsize=7, frameon=False, ncol=2)
a = ax[1]; ms = ["published", "stage1", "fused_E22", "yolo_pose", "keypoint_rcnn", "sleap", "dlc"]
fr = PR["fate"]; y = np.arange(len(ms))
for off, (w, c) in enumerate((("base", "#1f4e79"), ("tip", "#c55a11"), ("both", "#000000"))):
    a.barh(y + (off - 1) * 0.27, [fr[m][w] / fr[m]["n8not4"] for m in ms], height=0.25, color=c, label=f"GT {w}")
a.set_yticks(y); a.set_yticklabels([LAB[m].split(" (")[0] for m in ms], fontsize=7); a.set_xlabel("share of arms matched at 8 px but not 4 px\nthat reach 4 px with GT end(s)"); a.set_xlim(0, 0.5)
a.set_title("Ends explain at most ~40% of 8-not-4 arms"); a.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(F / "fig3_end_error_propagation.png", dpi=150); plt.close(fig)

# 4. strata: recall@4 by arm length and crowding
fig, ax = plt.subplots(2, 2, figsize=(10, 6))
names = ["stage1_curve_end", "fused_E22_curve_end", "yolo_pose_curve_end", "hydra_map_peaks", "fused_map_peaks"]
for i, end in enumerate(("base", "tip")):
    for j, (s, lab) in enumerate((("len", kp.LEN_LAB), ("crowd", kp.CROWD_LABS[end]))):
        a = ax[i, j]; w = 0.16
        for k, nm in enumerate(names):
            m = nm.replace("_curve_end", ""); st = P[end][nm]["strata_recall"][s]
            a.bar(np.arange(len(lab)) + (k - 2) * w, [st[l]["r4"] or 0 for l in lab], width=w, color=COL[m], label=LAB[m] + (" (curve end)" if "curve" in nm else ""))
        a.set_xticks(range(len(lab))); a.set_xticklabels([f"{l}\n(n {P[end][names[0]]['strata_recall'][s][l]['n']})" for l in lab], fontsize=7)
        a.set_ylabel(f"{end} recall at 4 px"); a.set_xlabel("GT arm length (px)" if s == "len" else f"distance to nearest other GT {end} (px)"); a.set_ylim(0, 0.8)
ax[0, 0].legend(fontsize=6.5, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(F / "fig4_strata_recall4.png", dpi=150); plt.close(fig)

# 5. landmarks: top-1 peak error CDF
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4)); x = np.linspace(0, 30, 301)
for k, (nm, title) in enumerate((("mouth", "Mouth (40 crops)"), ("madreporite", "Madreporite (71 crops)"), ("butthole", "Anus (438 crops)"))):
    a = ax[k]
    for src, c in (("hydra", "#000000"), ("fused", "#e69138")):
        d = LE[f"{nm}|{src}|6|none|top1"]; a.plot(x, [(d <= t).mean() for t in x], color=c, label="Hydra map" if src == "hydra" else "fused-network map")
    for t in (4, 8): a.axvline(t, color="0.85", lw=0.8, zorder=0)
    a.set_title(title); a.set_xlabel("error of the top peak (px)"); a.set_ylim(0, 1)
ax[0].set_ylabel("fraction of crops with the landmark"); ax[0].legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(F / "fig5_landmark_error_cdf.png", dpi=150); plt.close(fig)

# 6. example crops: disc close-ups with GT ends, stage-1 curve ends, Hydra base heat + peaks; and tips
PK = pickle.load(open(kp.KP / "cache/peaks.pkl", "rb")); C = kp.load_curves("stage1"); bs, ts = kp.curve_ends(C)
rng = np.random.default_rng(3)
def pick(lo, hi):
    c = [u for u in kp.UIDS if G[u]["n_arms"] >= 5 and lo <= np.median(G[u]["nn_base"]) < hi and not G[u]["ign"]]
    return c[int(rng.integers(len(c)))]
ex = [pick(0, 5), pick(5, 8), pick(8, 12), pick(12, 40)]
fig, ax = plt.subplots(3, 4, figsize=(13, 10))
bt = json.load(open(RS / "points.json"))["base"]["hydra_map_peaks"]["thr"]; tt = json.load(open(RS / "points.json"))["tip"]["hydra_map_peaks"]["thr"]
for k, u in enumerate(ex):
    r = kp.ROWS[kp.UIDS.index(u)]; im = np.asarray(Image.open(kp.B / "data" / r["image"]).convert("RGB")); g = G[u]; M = kp.hydra_maps(u, (8, 9))
    c = g["base"].mean(0); h = max(28, 1.6 * np.abs(g["base"] - c).max()); x0, x1, y0, y1 = c[0] - h, c[0] + h, c[1] - h, c[1] + h
    pk = PK[("hydra", 8, 2, "none")][u]; pk = pk[pk[:, 2] >= bt]
    a = ax[0, k]; a.imshow(im); a.set_xlim(x0, x1); a.set_ylim(y1, y0)
    for arm in r["arms_raw"]:
        arm = np.asarray(arm); a.plot(arm[:, 0], arm[:, 1], color="w", lw=0.6, alpha=0.7)
    a.plot(g["base"][:, 0], g["base"][:, 1], "o", mfc="none", mec="#00ff66", ms=7, mew=1.2, label="GT base")
    a.plot(bs[u][:, 0], bs[u][:, 1], "x", color="#ff3b3b", ms=6, mew=1.2, label="stage-1 curve start")
    a.set_title(f"median base spacing {np.median(g['nn_base']):.1f} px", fontsize=8); a.axis("off")
    a = ax[1, k]; a.imshow(M[8], cmap="gray", vmin=0, vmax=1); a.set_xlim(x0, x1); a.set_ylim(y1, y0)
    a.plot(g["base"][:, 0], g["base"][:, 1], "o", mfc="none", mec="#00ff66", ms=7, mew=1.2, label="GT base")
    a.plot(pk[:, 0], pk[:, 1], "+", color="#ffbf00", ms=8, mew=1.4, label=f"Hydra base peaks (thr {bt})"); a.axis("off")
    a = ax[2, k]; a.imshow(im); a.imshow(M[9], cmap="magma", alpha=0.45, vmin=0, vmax=1)
    tp = PK[("hydra", 9, 3, "cent")][u]; tp = tp[tp[:, 2] >= tt]
    a.plot(g["tip"][:, 0], g["tip"][:, 1], "o", mfc="none", mec="#00ff66", ms=7, mew=1.2, label="GT tip")
    a.plot(ts[u][:, 0], ts[u][:, 1], "x", color="#ff3b3b", ms=6, mew=1.2, label="stage-1 curve end")
    a.plot(tp[:, 0], tp[:, 1], "+", color="#4fc3f7", ms=8, mew=1.4, label=f"Hydra tip peaks (thr {tt})"); a.axis("off")
ax[0, 0].legend(fontsize=7, loc="lower left"); ax[1, 0].legend(fontsize=7, loc="lower left"); ax[2, 0].legend(fontsize=7, loc="lower left")
ax[0, 0].text(-0.05, 0.5, "image, disc close-up", transform=ax[0, 0].transAxes, rotation=90, va="center", ha="right")
ax[1, 0].text(-0.05, 0.5, "Hydra base map", transform=ax[1, 0].transAxes, rotation=90, va="center", ha="right")
ax[2, 0].text(-0.05, 0.5, "whole crop + tip map", transform=ax[2, 0].transAxes, rotation=90, va="center", ha="right")
fig.tight_layout(); fig.savefig(F / "fig6_examples.png", dpi=110); plt.close(fig)
print("examples", ex)
