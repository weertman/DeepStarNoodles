#!/usr/bin/env python3
"""Stage-2 ablations on val: paired group bootstrap (180 split_group_id groups, 2000 draws, seed 0) of F1 at 2-8 px.
Point F1 + P/R per system, and delta (B - A) with 95% CI and P(delta <= 0) for each pair. Paper matcher (s1fit.ev).
    ablate.py OUT.json"""
import json, sys
from pathlib import Path
import numpy as np
S2 = Path(__file__).resolve().parents[2]; B = S2.parents[1]
sys.path[:0] = [str(S2.parent), str(S2)]
import boot  # noqa: E402  (counts, f1)
TOLS = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
SYS = {
    "stage2_final_e2e": S2 / "final/e2e/val_preds_final.json",
    "stage2_ens4_noheads_e2e": S2 / "final/e2e/val_preds_ens4_noheads.json",
    "stage2_published_tta8_e2e": S2 / "final/e2e/val_preds_published_tta8.json",
    "stage1_e2e": S2.parent / "stage1/val_preds.json",
    "stage1_cache": S2 / "runs/published_refit/val_preds.json",
    "published": S2 / "runs/published_refit/val_preds_plain.json",
    "yolo26s_pose": B / "methods/yolo_pose/final/val_preds_base.json",
}
PAIRS = [("stage1_e2e", "stage2_final_e2e"), ("published", "stage2_final_e2e"), ("yolo26s_pose", "stage2_final_e2e"),
         ("stage2_ens4_noheads_e2e", "stage2_final_e2e"), ("stage1_e2e", "stage2_ens4_noheads_e2e"),
         ("stage1_e2e", "stage2_published_tta8_e2e"), ("yolo26s_pose", "stage2_published_tta8_e2e"),
         ("stage2_published_tta8_e2e", "stage2_ens4_noheads_e2e"), ("yolo26s_pose", "stage1_e2e"), ("published", "stage1_e2e")]
C, G = {}, None
for k, p in SYS.items():
    if not p.is_file(): print("missing", k, p); continue
    d = json.load(open(p)); rows = boot.hc.rows("val"); d = {r["uid"]: d.get(r["uid"], []) for r in rows}
    C[k], G = boot.counts(d, TOLS)
ug, inv = np.unique(G, return_inverse=True)
GC = {}
for k, c in C.items():
    g = np.zeros((len(ug),) + c.shape[1:]); np.add.at(g, inv, c); GC[k] = g
rng = np.random.default_rng(0); idx = rng.integers(0, len(ug), (2000, len(ug)))
out = {"point": {}, "pairs": {}}
for k, g in GC.items():
    t = g.sum(0); tp, fp, fn = t[:, 0], t[:, 1], t[:, 2]
    out["point"][k] = {f"{int(tl)}": dict(f1=round(float(boot.f1(t)[i]), 4), p=round(float(tp[i] / max(tp[i] + fp[i], 1)), 4),
                                           r=round(float(tp[i] / max(tp[i] + fn[i], 1)), 4)) for i, tl in enumerate(TOLS)}
for a, b in PAIRS:
    if a not in GC or b not in GC: continue
    d = boot.f1(GC[b][idx].sum(1)) - boot.f1(GC[a][idx].sum(1)); pt = boot.f1(GC[b].sum(0)) - boot.f1(GC[a].sum(0))
    out["pairs"][f"{b} - {a}"] = {f"{int(tl)}": dict(delta=round(float(pt[i]), 4), ci95=[round(float(np.percentile(d[:, i], 2.5)), 4),
                                  round(float(np.percentile(d[:, i], 97.5)), 4)], p_le0=round(float((d[:, i] <= 0).mean()), 4))
                                  for i, tl in enumerate(TOLS)}
json.dump(out, open(sys.argv[1], "w"), indent=1)
for k, v in out["point"].items(): print(f"{k:28s}", " ".join(f"@{t} {v[t]['f1']:.4f}" for t in v))
for k, v in out["pairs"].items(): print(f"{k:56s}", " ".join(f"@{t} {v[t]['delta']:+.4f} [{v[t]['ci95'][0]:+.4f},{v[t]['ci95'][1]:+.4f}]" for t in v))
