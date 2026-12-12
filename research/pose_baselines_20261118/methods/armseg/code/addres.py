#!/usr/bin/env python3
"""addres.py metrics.json exp_id round "description" gpu_h "notes"  -> append one results.jsonl line (local)"""
import json, sys
m = json.load(open(sys.argv[1]))
v = {k: m[k] for k in ("precision", "recall", "f1", "group_macro_f1")}
v["f1_by_arm_count"] = {k: round(x["f1"], 4) for k, x in m["by_arm_count"].items()}
v["chamfer_median_px"] = m["chamfer_median_px"]
for k in ("precision", "recall", "f1", "group_macro_f1"):
    v[k] = round(v[k], 4)
row = {"exp_id": sys.argv[2], "round": int(sys.argv[3]), "description": sys.argv[4], "val": v,
       "train_gpu_hours": float(sys.argv[5]), "infer_crops_per_s_rough": None, "notes": sys.argv[6]}
open("$CAMPAIGN/methods/armseg/results.jsonl", "a").write(json.dumps(row) + "\n")
print(row["exp_id"], v["f1"])
