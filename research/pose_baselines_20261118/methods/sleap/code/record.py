#!/usr/bin/env python3
"""Append one experiment to results.jsonl from a fetched metrics.json (run locally).

    python record.py --exp bu_k8_v1 --round 1 --metrics path/metrics.json --desc "..." --gpu-hours 1.2 \
        --crops-per-s 30 --notes "..."
"""
import argparse, json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True); ap.add_argument("--round", type=int, required=True)
ap.add_argument("--metrics", required=True); ap.add_argument("--desc", required=True)
ap.add_argument("--gpu-hours", type=float, default=None); ap.add_argument("--crops-per-s", type=float, default=None)
ap.add_argument("--notes", default="")
a = ap.parse_args()
m = json.loads(Path(a.metrics).read_text())
row = {"exp_id": a.exp, "round": a.round, "description": a.desc,
       "val": {k: m[k] for k in ("precision", "recall", "f1", "group_macro_f1")} |
              {"f1_by_arm_count": {k: v["f1"] for k, v in m["by_arm_count"].items()},
               "chamfer_median_px": m["chamfer_median_px"], "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
               "arm_count_mae": m["arm_count_mae"]},
       "train_gpu_hours": a.gpu_hours, "infer_crops_per_s_rough": a.crops_per_s, "notes": a.notes}
out = Path(__file__).resolve().parents[1] / "results.jsonl"
with open(out, "a") as f:
    f.write(json.dumps(row) + "\n")
print("appended", a.exp, row["val"]["f1"])
