#!/usr/bin/env python3
"""Collect every evaluated snapshot into results.jsonl (one row per run x epoch): evalvar choices, harness at the
F1@8-chosen point (by8) and at the sum-chosen point, tolerance curve, dense-map quality, monitor."""
import json, pathlib
D = pathlib.Path(__file__).resolve().parents[1]; R = D / "runs"
HYP = {"c0_control": "paired control: stage-2 strong-aug recipe (= A), same seed / augmentation stream as M1, no teacher",
       "d1_maps": "(1) H9's 18 dense maps: hydra_loss to its 10 activated maps (w 1) + support-weighted MSE to its 8 embedding channels (w 0.5)",
       "d2_anchor": "(2) H9's anchor heatmap: quality-focal BCE to sigmoid(teacher anchor logits) (w 1)",
       "d3_curves": "(3) H9's final curves + scores on the student's own proposals: score-weighted geometry loss (w 0.5) + quality-focal score loss (w 1)",
       "d4_all": "(1)+(2)+(3) together, same weights (round 2; not a single hypothesis)"}
def j(p):
    try: return json.load(open(p))
    except Exception: return None
rows = []
for n, h in HYP.items():
    mon = {r["epoch"]: r for r in (j(R / n / "monitor.json") or [])}
    for ep in (60, 70, 80):
        op = R / n / f"ep{ep:03d}"; ch = j(f"{op}_choice.json")
        if not ch: continue
        row = dict(run=n, hypothesis=h, epoch=ep, ckpt=str(op) + ".pt", monitor_noNMS=mon.get(ep),
                   evalvar_best_f1_8=ch["best_f1_8"], evalvar_best_sum=ch["best_sum"])
        for tag, sfx in (("harness_by8", "_by8"), ("harness_sum", "")):
            s, t, c = j(f"{op}{sfx}_score.json"), j(f"{op}{sfx}_tols.json"), j(f"{op}{sfx}_config.json")
            if s and t:
                row[tag] = dict(nms=c["nms"], tau=c["tau"], f1_8=s["f1"], p_8=s["precision"], r_8=s["recall"], f1_4=t["f1_4"],
                                tols={k: v for k, v in t.items() if k.startswith("f1_")}, chamfer_median_px=s.get("chamfer_median_px"),
                                group_macro_f1=s.get("group_macro_f1"), arm_count_mae=s.get("arm_count_mae"))
        dn = j(R / n / f"dense_ep{ep:03d}.json")
        if dn:
            row["dense"] = {k: dn["dense_ours"][k] for k in ("support_dice", "emb_centroid_acc", "base_recall6", "tip_recall6", "mouth_recall6", "madreporite_recall6", "base_err_med", "tip_err_med")}
            row["oracle_gt_anchors"] = {k: dn["oracle_gt_anchors"][k] for k in ("f1_8", "f1_4")}
        rows.append(row)
# speed (harness --bench, GPU1, interleaved with E22, 160 crops) and complexity of best/
for rep in (1, 2):
    for tag, name in (("e22_d4best", "E22 (stage-1 single best, same network)"), ("d4best", "best/ = d4_all ep080 (NMS5 tau 0.24)")):
        b = j(R / f"bench_{tag}_{rep}.json")
        if b:
            rows.append(dict(kind="bench", run=name, rep=rep, gpu="GPU1 RTX A6000 (no other job during the bench)",
                             b1_crops_s=b["by_batch"]["1"]["crops_per_s"], b1_p50_ms=b["by_batch"]["1"]["latency_ms_p50"],
                             b16_crops_s=b["by_batch"]["16"]["crops_per_s"], b32_crops_s=b["by_batch"]["32"]["crops_per_s"]))
cx = j(D / "best/complexity.json")
if cx:
    rows.append(dict(kind="complexity", run="best/", params_total=cx["params_total"], gflops_per_crop=cx["gflops_per_crop"], weights_mb=cx["weights_mb"]))
# student vs teacher (H9 at its @8 point) agreement, val and first 1,000 train crops
for split, fn in (("val", "agree_ep080_by8.txt"), ("train1000", "agree_train1000_ep080_by8.txt")):
    try:
        for line in open(D / "analysis" / fn):
            name, js = line.split(" ", 1)
            if name != "teacher":
                rows.append(dict(kind="agreement_with_H9", split=split, run=name, **json.loads(js)))
    except FileNotFoundError:
        pass
with open(D / "results.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print(len(rows), "rows")
