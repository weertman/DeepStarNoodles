#!/usr/bin/env python3
"""Statistics of the method comparison on one split.

For every method with per-crop predictions: arm matches at several Chamfer tolerances, F1 and
group-macro F1, and a paired cluster bootstrap over split_group_id (the same resampled groups for
every method) of each method's F1 and of its difference from ours. p-values are two-sided bootstrap
p-values of the difference; Holm adjustment over the baselines at the primary 8 px tolerance.

    python stats.py [--split val] [--draws 2000]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "$DSN_REPO/CORE")
from deepstarnoodles.evaluate_decode import match_arms
from deepstarnoodles.dataset import _resample_polyline
from scipy.spatial.distance import cdist

def match_all_tols(dec, gt, tols):
    """match_arms at every tolerance from one distance matrix (same Chamfer, same closest-first order)."""
    if not dec or not gt:
        return [(0, len(dec), len(gt))] * len(tols)
    dd = [_resample_polyline(d, spacing=2.0) for d in dec]
    pairs = []
    for i, d in enumerate(dd):
        for j, g in enumerate(gt):
            D = cdist(d, g)
            pairs.append((0.5 * (float(D.min(1).mean()) + float(D.min(0).mean())), i, j))
    pairs.sort()
    out = []
    for tol in tols:
        ud, ug, tp = set(), set(), 0
        for c, i, j in pairs:
            if c > tol: break
            if i in ud or j in ug: continue
            ud.add(i); ug.add(j); tp += 1
        out.append((tp, len(dec) - tp, len(gt) - tp))
    return out

B = Path(__file__).resolve().parents[1]
TOLS = [2, 3, 4, 5, 6, 8, 10, 12, 16]
LABELS = {"ours": "Ours", "ours_tta": "Ours, 8 views", "stage1": "Ours, stage 1 decoding", "fused_e22": "Fused network (E22)", "h9": "Fused SSL hybrid (H9)", "d4": "Fast fused, distilled (D4)", "keypoint_rcnn": "Keypoint R-CNN", "yolo_pose": "YOLO26 pose", "armseg": "Arm instance seg.",
          "sleap": "SLEAP", "dlc": "DeepLabCut 3", "classical": "Classical (no NN)"}
ap = argparse.ArgumentParser(); ap.add_argument("--split", default="val"); ap.add_argument("--draws", type=int, default=2000)
ap.add_argument("--seed", type=int, default=20261118); ap.add_argument("--ref", default="ours"); a = ap.parse_args()
lab = B / ("data/val.jsonl" if a.split == "val" else "test_locked/test.jsonl")
rows = [json.loads(l) for l in open(lab)]
src = {"ours": B / f"anchor/ours_{a.split}.json"}
for k in LABELS:
    if k == "ours_tta":
        continue                                   # multi-pass results are not reported
    elif k in ("stage1", "fused_e22", "h9", "d4"):
        p = B / "ours_hc" / "readout" / (f"test_preds_{k}.json" if a.split == "test" else f"val_preds_{k}.json")
        if p.exists(): src[k] = p
    elif k != "ours":
        p = B / "methods" / k / "final" / f"{a.split}_preds_base.json"   # base version: one model, one pass
        if p.exists(): src[k] = p
groups = sorted({r["split_group_id"] for r in rows}); gi = {g: i for i, g in enumerate(groups)}
bands = {"3-7": lambda n: n <= 7, "8-12": lambda n: (n >= 8) & (n <= 12), "13+": lambda n: n >= 13}
counts = {}   # method -> array [tol, crop, (tp, fp, fn)]
for m, p in src.items():
    pred = json.loads(p.read_text())
    c = np.zeros((len(TOLS), len(rows), 3))
    for j, r in enumerate(rows):
        gt = [np.asarray(g, np.float32) for g in r["arms_gt"]]
        dec = [np.asarray(d, np.float32).reshape(-1, 2) for d in pred.get(r["uid"], [])]
        dec = [d for d in dec if len(d) >= 2]
        for t, v in enumerate(match_all_tols(dec, gt, TOLS)):
            c[t, j] = v
    counts[m] = c
crop_group = np.array([gi[r["split_group_id"]] for r in rows]); ng = len(groups)
narms = np.array([len(r["arms_gt"]) for r in rows])

def f1(tp, fp, fn):
    return np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-9), 0.0)

def per_group(c):            # [tol, group, 3]
    out = np.zeros((c.shape[0], ng, 3))
    for t in range(c.shape[0]):
        for k in range(3):
            out[t, :, k] = np.bincount(crop_group, weights=c[t, :, k], minlength=ng)
    return out

rng = np.random.default_rng(a.seed)
draw = rng.integers(0, ng, size=(a.draws, ng)); w = np.stack([np.bincount(d, minlength=ng) for d in draw])  # [draws, groups]
res = {"split": a.split, "crops": len(rows), "groups": ng, "draws": a.draws, "tolerances_px": TOLS, "methods": {}}
G = {m: per_group(c) for m, c in counts.items()}
boot = {m: f1(*np.moveaxis(np.einsum("dg,tgk->tdk", w, g), -1, 0)) for m, g in G.items()}   # [tol, draws]
for m, g in G.items():
    tot = g.sum(1)
    e = {"label": LABELS[m], "f1": f1(*tot.T).round(4).tolist(),
         "f1_ci95": np.percentile(boot[m], [2.5, 97.5], axis=1).T.round(4).tolist(),
         "group_macro_f1_8px": round(float(f1(*G[m][TOLS.index(8)].T).mean()), 4),
         "precision_8px": round(float(tot[TOLS.index(8), 0] / max(tot[TOLS.index(8), :2].sum(), 1)), 4),
         "recall_8px": round(float(tot[TOLS.index(8), 0] / max(tot[TOLS.index(8), [0, 2]].sum(), 1)), 4)}
    t8 = TOLS.index(8); e["f1_by_arm_count_8px"] = {b: round(float(f1(*counts[m][t8][fn(narms)].sum(0))), 4) for b, fn in bands.items()}
    if m != a.ref:
        d = boot[m] - boot[a.ref]; obs = np.array(e["f1"]) - np.array(f1(*G[a.ref].sum(1).T))
        e["diff_vs_ours"] = obs.round(4).tolist()
        e["diff_ci95"] = np.percentile(d, [2.5, 97.5], axis=1).T.round(4).tolist()
        e["p_two_sided"] = np.minimum(1, 2 * np.minimum((d <= 0).mean(1), (d >= 0).mean(1))).round(4).tolist()
        gm = f1(*np.moveaxis(G[m][t8], -1, 0)) - f1(*np.moveaxis(G[a.ref][t8], -1, 0))   # per-group F1 diff
        bgm = (w * gm).sum(1) / w.sum(1)
        e["group_macro_diff_8px"] = round(float(gm.mean()), 4); e["group_macro_diff_ci95_8px"] = np.percentile(bgm, [2.5, 97.5]).round(4).tolist()
        e["groups_better_worse_tied_8px"] = [int((gm > 1e-9).sum()), int((gm < -1e-9).sum()), int((abs(gm) <= 1e-9).sum())]
    res["methods"][m] = e
base = [m for m in res["methods"] if m != a.ref]
ps = sorted((res["methods"][m]["p_two_sided"][TOLS.index(8)], m) for m in base)
for i, (p, m) in enumerate(ps):
    res["methods"][m]["p_holm_8px"] = round(min(1.0, max(p * (len(ps) - k) for k, (p, _) in enumerate(ps[:i + 1]))), 4)
out = B / "viz" / f"stats_{a.split}{'' if a.ref == 'ours' else '_ref_' + a.ref}.json"; res["reference"] = a.ref; out.write_text(json.dumps(res, indent=1))
t8 = TOLS.index(8)
print(f"{'method':20s} {'F1@8':>6} {'95% CI':>15} {'diff':>7} {'95% CI of diff':>17} {'p':>6} {'Holm':>6}  F1@4   diff@4")
for m, e in res["methods"].items():
    line = f"{e['label']:20s} {e['f1'][t8]:6.3f} [{e['f1_ci95'][t8][0]:.3f}, {e['f1_ci95'][t8][1]:.3f}]"
    if m != a.ref:
        line += f" {e['diff_vs_ours'][t8]:+7.3f} [{e['diff_ci95'][t8][0]:+.3f}, {e['diff_ci95'][t8][1]:+.3f}] {e['p_two_sided'][t8]:6.3f} {e['p_holm_8px']:6.3f}  {e['f1'][2]:.3f} {e['diff_vs_ours'][2]:+.3f}"
    else:
        line += f" {'':58s}{e['f1'][2]:.3f}"
    print(line)
print(out)
