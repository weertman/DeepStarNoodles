#!/usr/bin/env python3
"""Predict val once at a low score threshold, sweep post-processing on val, score the best with harness/score.py.

    python sweep.py --exp e001 [--weights runs/e001/weights/best.pt] [--imgsz 640] [--end2end 1] [--tag e2e]
Writes runs/<exp>/sweep_<tag>.json (all configs), preds_<tag>.json + metrics_<tag>.json (best, official scorer),
and cfg_<tag>.json (a predictor config that reproduces the best).
"""
import argparse, importlib.util, itertools, json, subprocess, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from postproc import postprocess  # noqa: E402

PB = Path("/workspace/pb"); ROOT = PB / "methods/yolo_pose"
spec = importlib.util.spec_from_file_location("score", PB / "harness/score.py")
score = importlib.util.module_from_spec(spec); spec.loader.exec_module(score)

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True); ap.add_argument("--weights"); ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--end2end", type=int, default=1); ap.add_argument("--iou", type=float, default=0.7)
ap.add_argument("--tag", default=None); ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--smooth", default="0", help="comma list of Chaikin iterations to try")
ap.add_argument("--dedup", default="0,4,6,8")
a = ap.parse_args()
tag = a.tag or ("e2e" if a.end2end else f"nms{a.iou}")
run = ROOT / "runs" / a.exp
weights = a.weights or str(run / "weights/best.pt")
rows = [json.loads(l) for l in open(PB / "data/val.jsonl")]
gts = [[np.asarray(g, np.float32) for g in r["arms_gt"]] for r in rows]
images = [np.asarray(Image.open(PB / "data" / r["image"]).convert("RGB")) for r in rows]

from predictor import Predictor  # noqa: E402
pred = Predictor("cuda", weights=weights, imgsz=a.imgsz, conf=0.01, raw_conf=0.01, iou=a.iou, max_det=60, end2end=bool(a.end2end))
t = time.time(); raw = []
for i in range(0, len(images), a.batch):
    raw += pred.raw(images[i:i + a.batch])
dt = time.time() - t
print(f"raw predict {len(images)} crops in {dt:.1f}s ({len(images)/dt:.1f} crops/s)", flush=True)


def evaluate(cfg):
    tot = np.zeros(3); groups = {}
    for r, g, (sc, xy, kc) in zip(rows, gts, raw):
        dec = [np.asarray(p, np.float32) for p in postprocess(sc, xy, kc, **cfg)]
        dec = [d for d in dec if len(d) >= 2]
        m = score.match_arms(dec, g, score.TOL)
        v = np.array([m["tp"], m["fp"], m["fn"]], float)
        tot += v; groups.setdefault(r["split_group_id"], np.zeros(3)); groups[r["split_group_id"]] += v
    p, rc, f = score.prf(*tot)
    return dict(precision=p, recall=rc, f1=f, group_macro_f1=float(np.mean([score.prf(*x)[2] for x in groups.values()])))


grid = dict(conf=[round(0.05 * i, 2) for i in range(1, 15)], dedup_px=[float(x) for x in a.dedup.split(",")],
            smooth=[int(x) for x in a.smooth.split(",")])
results = []
for vals in itertools.product(*grid.values()):
    cfg = dict(zip(grid.keys(), vals)); cfg["max_det"] = 60
    m = evaluate(cfg); results.append({**cfg, **m})
results.sort(key=lambda x: -x["f1"])
for x in results[:3]:
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in x.items()})
best = {k: results[0][k] for k in ("conf", "dedup_px", "smooth", "max_det")}
(run / f"sweep_{tag}.json").write_text(json.dumps(results, indent=0))
cfg = dict(weights=weights, imgsz=a.imgsz, iou=a.iou, end2end=bool(a.end2end), **best)
(run / f"cfg_{tag}.json").write_text(json.dumps(cfg, indent=1))
preds = {r["uid"]: [np.asarray(p).round(3).tolist() for p in postprocess(sc, xy, kc, **best)] for r, (sc, xy, kc) in zip(rows, raw)}
(run / f"preds_{tag}.json").write_text(json.dumps(preds))
subprocess.run([sys.executable, str(PB / "harness/score.py"), "--pred", str(run / f"preds_{tag}.json"), "--split", "val",
                "--out", str(run / f"metrics_{tag}.json")], cwd=PB, check=True, stdout=subprocess.DEVNULL)
m = json.loads((run / f"metrics_{tag}.json").read_text())
print("OFFICIAL", tag, json.dumps({k: m[k] for k in ("precision", "recall", "f1", "group_macro_f1", "chamfer_median_px")}),
      json.dumps(m["by_arm_count"]), f"crops/s~{len(images)/dt:.1f}")
