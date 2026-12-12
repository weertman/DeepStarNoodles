"""Turn a refreshed generation (train crops with pixel augmentation, Hydra rerun) into an eval_d fit set:
<out>/rows.jsonl (uid, arms_gt from the npz arm_points, split_group_id) and <out>/cache/<uid>.pt {x, raw}.
    gen_to_fitset.py STUDY_ROOT OUT [--uids train_sub1000.jsonl] [--check]"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument("study"); ap.add_argument("out")
ap.add_argument("--uids", default="$CAMPAIGN/data/train_sub1000.jsonl")
ap.add_argument("--check", action="store_true"); a = ap.parse_args()
study, out = Path(a.study), Path(a.out); (out / "cache").mkdir(parents=True, exist_ok=True)
idx = list(csv.DictReader(open(study / "indexes/all_train.csv")))
want = {json.loads(l)["uid"]: json.loads(l) for l in open(a.uids)}
man = json.load(open(study / "cache/train_manifest.json"))
rows = []; nchk = 0
for rec in man["records"]:
    uid = idx[rec["source_row_index"]]["uid"]
    if uid not in want: continue
    z = np.load(study / "cache" / rec["cache_file"])
    pts, off = z["arm_points"], z["arm_offsets"]
    arms = [pts[off[i]:off[i + 1]].astype(float) for i in range(len(off) - 1)]
    au = rec["augmentation"]
    if a.check and not au["flip_x"] and not au["flip_y"] and au["rotate_k"] == 0 and nchk < 5:
        g = [np.asarray(v, float) for v in want[uid]["arms_gt"]]
        print(uid, "n arms npz/jsonl", len(arms), len(g), "pts", [len(v) for v in arms[:3]], [len(v) for v in g[:3]],
              "max |diff| first arm", float(np.abs(arms[0][:min(len(arms[0]), len(g[0]))] - g[0][:min(len(arms[0]), len(g[0]))]).max()) if arms and g else None)
        nchk += 1
    x = torch.from_numpy(z["image"].copy()).permute(2, 0, 1).float().div_(255).half()
    torch.save({"x": x, "raw": torch.from_numpy(z["raw"].astype(np.float32))}, out / "cache" / f"{uid}.pt")
    rows.append(dict(uid=uid, arms_gt=[v.round(3).tolist() for v in arms], split_group_id=want[uid]["split_group_id"],
                     augmentation=au))
with open(out / "rows.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print("fit set", len(rows), "crops ->", out)
