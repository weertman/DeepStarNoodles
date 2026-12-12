#!/usr/bin/env python3
"""Append one results.jsonl line from a local_eval/<exp dir>/metrics.json (+ postproc.json).

    python add_result.py <local_eval subdir> <exp_id> <round> "<description>" <train_gpu_hours> [notes] [crops_per_s]
"""
import json, sys
from pathlib import Path
D = Path(__file__).resolve().parents[1]
sub, exp, rnd, desc, gh = sys.argv[1:6]
notes = sys.argv[6] if len(sys.argv) > 6 else ""
cps = float(sys.argv[7]) if len(sys.argv) > 7 else None
m = json.loads((D / "local_eval" / sub / "metrics.json").read_text())
pp = D / "local_eval" / sub / "postproc.json"
if pp.exists():
    desc += f"; postproc {pp.read_text().strip()}"
val = {k: m[k] for k in ("precision", "recall", "f1", "group_macro_f1")}
val["f1_by_arm_count"] = {k: v["f1"] for k, v in m["by_arm_count"].items()}
val["chamfer_median_px"] = m["chamfer_median_px"]
line = dict(exp_id=exp, round=int(rnd), description=desc, val=val, train_gpu_hours=float(gh),
            infer_crops_per_s_rough=cps, notes=notes)
with open(D / "results.jsonl", "a") as f:
    f.write(json.dumps(line) + "\n")
print(exp, val["f1"], val["group_macro_f1"], val["f1_by_arm_count"])
