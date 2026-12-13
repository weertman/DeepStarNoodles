#!/usr/bin/env python3
"""Append a sweep result (replicated scorer) to results.jsonl.
    python rec_sweep.py <exp_id> <round> <desc> '<json of best_of row>' [notes]"""
import json, sys
from pathlib import Path
exp, rnd, desc, row = sys.argv[1], int(sys.argv[2]), sys.argv[3], json.loads(sys.argv[4].replace("'", '"'))
notes = sys.argv[5] if len(sys.argv) > 5 else "sweep.py replicated scorer"
pp = {k: row[k] for k in ("min_score", "dedup_px", "min_nodes") if k in row}
r = {"exp_id": exp, "round": rnd, "description": desc + f" (post-proc {pp})",
     "val": {k: row[k] for k in ("precision", "recall", "f1", "group_macro_f1")},
     "train_gpu_hours": None, "infer_crops_per_s_rough": None, "notes": notes}
with open(Path(__file__).resolve().parents[1] / "results.jsonl", "a") as f:
    f.write(json.dumps(r) + "\n")
print("appended", exp, r["val"]["f1"])
