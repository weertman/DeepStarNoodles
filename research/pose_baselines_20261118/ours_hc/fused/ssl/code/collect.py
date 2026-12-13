"""Append results.jsonl rows for one evaluated run: python collect.py <exp label> <run> <ep tag> [key=value ...]"""
import json, sys
lab, run, ep = sys.argv[1:4]; extra = dict(a.split("=", 1) for a in sys.argv[4:])
R = f"../runs/{run}/{ep}"
cfg = json.load(open(R + "_config.json")); ch = json.load(open(R + "_choice.json"))
row = {"exp": f"{lab} {run} {ep} harness (sum-chosen)", **extra, "tau": cfg["tau"], "nms": cfg["nms"]}
row.update(json.load(open(R + "_tols.json")))
sc = json.load(open(R + "_score.json"))
for k, k2 in (("group_macro_f1", "group_macro_f1"), ("chamfer_median_px", "chamfer_median_px"), ("count_mae", "arm_count_mae")):
    if k2 in sc: row[k] = sc[k2]
try:
    b8 = json.load(open(R + "_by8_config.json")); row["harness_at_f1_8_choice"] = {"tau": b8["tau"], "nms": b8["nms"], **json.load(open(R + "_by8_tols.json"))}
except FileNotFoundError:
    pass
row["evalvar_best_f1_8"] = ch["best_f1_8"]; row["evalvar_best_sum"] = ch["best_sum"]
row["monitor"] = json.load(open(f"../runs/{run}/monitor.json"))
rows = [row]
try:
    ev = json.load(open(f"../runs/{run}/eval_{ep}.json"))
    rows.append({"exp": f"{lab} dense quality / oracle (evaluate.py)", "dense": ev["dense_ours"], "oracle": {"f1_4": ev["oracle_gt_anchors"]["f1_4"], "f1_8": ev["oracle_gt_anchors"]["f1_8"]}})
except FileNotFoundError:
    pass
with open("../results.jsonl", "a") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print(json.dumps(rows)[:3000])
