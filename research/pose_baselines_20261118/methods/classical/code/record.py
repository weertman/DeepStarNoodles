"""Score a prediction file with the official harness scorer and append to results.jsonl.
python record.py --pred P --exp E --round N --desc "..." [--notes "..."] [--speed crops/s]"""
import argparse, json, subprocess, os
from pathlib import Path
B = Path("$CAMPAIGN")
PY = "$HOME/miniforge3/envs/pytorch-cu124/bin/python"  # torch needed by the harness import; CPU only
ap = argparse.ArgumentParser()
ap.add_argument("--pred"); ap.add_argument("--exp"); ap.add_argument("--round", type=int); ap.add_argument("--desc")
ap.add_argument("--notes", default=""); ap.add_argument("--speed", type=float, default=None)
a = ap.parse_args()
out = Path(a.pred).with_name(Path(a.pred).stem + "_metrics.json")
env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
subprocess.run(["taskset", "-c", "0-15", PY, str(B / "harness/score.py"), "--pred", a.pred, "--split", "val", "--out", str(out)],
               check=True, env=env, stdout=subprocess.DEVNULL)
m = json.loads(out.read_text())
val = {k: m[k] for k in ("precision", "recall", "f1", "group_macro_f1", "chamfer_median_px")}
val["f1_by_arm_count"] = {k: v["f1"] for k, v in m["by_arm_count"].items()}
rec = {"exp_id": a.exp, "round": a.round, "description": a.desc, "val": val, "train_gpu_hours": 0.0,
       "infer_crops_per_s_rough": a.speed, "notes": a.notes}
with open(B / "methods/classical/results.jsonl", "a") as f:
    f.write(json.dumps(rec) + "\n")
print(json.dumps(val))
