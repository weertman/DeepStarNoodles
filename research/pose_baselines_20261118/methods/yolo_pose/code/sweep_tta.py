#!/usr/bin/env python3
"""TTA sweep on val: predict all 8 dihedral views once, then for each view subset and merge radius fuse,
sweep conf x dedup, and score the best with the official scorer.

    python sweep_tta.py --exp e001 --iou 0.7 --end2end 0 [--tta 2,4,8] [--merge 4,6,8] [--dedup 6,8,10]
"""
import argparse, importlib.util, itertools, json, subprocess, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from postproc import postprocess, VIEWS, fuse_views  # noqa: E402
from predictor import Predictor  # noqa: E402
from fasteval import FastEval  # noqa: E402
import pickle

PB = Path("/workspace/pb"); ROOT = PB / "methods/yolo_pose"
spec = importlib.util.spec_from_file_location("score", PB / "harness/score.py")
score = importlib.util.module_from_spec(spec); spec.loader.exec_module(score)

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True); ap.add_argument("--weights"); ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--end2end", type=int, default=0); ap.add_argument("--iou", type=float, default=0.7)
ap.add_argument("--tag", default="tta"); ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--tta", default="2,4,8"); ap.add_argument("--merge", default="4,6,8")
ap.add_argument("--dedup", default="0,6,8,10"); ap.add_argument("--min_raw", type=float, default=0.01)
ap.add_argument("--confs", default=",".join(str(round(0.05 * i, 2)) for i in range(1, 17)))
ap.add_argument("--kp", default="mean"); ap.add_argument("--pad", type=int, default=0); ap.add_argument("--pad_mode", default="constant")
ap.add_argument("--cache", default=None, help="pickle of the 8-view raw predictions (reused if it exists)")
a = ap.parse_args()
run = ROOT / "runs" / a.exp
weights = a.weights or str(run / "weights/best.pt")
rows = [json.loads(l) for l in open(PB / "data/val.jsonl")]
gts = [[np.asarray(g, np.float32) for g in r["arms_gt"]] for r in rows]
images = [np.asarray(Image.open(PB / "data" / r["image"]).convert("RGB")) for r in rows]
cache = Path(a.cache) if a.cache else run / f"rawviews_{Path(weights).stem}_{a.imgsz}_{'e2e' if a.end2end else a.iou}_{a.min_raw}{f'_pad{a.pad}' if a.pad else ''}{'' if a.pad_mode == 'constant' else '_' + a.pad_mode}.pkl"
ntta = [int(x) for x in a.tta.split(",")]
if cache.exists():
    pv = pickle.loads(cache.read_bytes())
else:
    pred = Predictor("cuda", weights=weights, imgsz=a.imgsz, conf=0.01, raw_conf=a.min_raw, iou=a.iou, max_det=60,
                     end2end=bool(a.end2end), pad=a.pad, pad_mode=a.pad_mode)
    t = time.time(); pv = []
    for i in range(0, len(images), a.batch):
        pv += pred.raw_views(images[i:i + a.batch], VIEWS[max(ntta)])
    print(f"{max(ntta)}-view raw predict {len(images)} crops in {time.time() - t:.1f}s", flush=True)
    cache.write_bytes(pickle.dumps(pv))
FE = FastEval(rows)
idx = {v: i for i, v in enumerate(VIEWS[len(pv[0])])}  # cache holds VIEWS[8] or VIEWS[max(tta)]


def evaluate(fused, cfg):
    tot = np.zeros(3); groups = {}
    for r, g, f in zip(rows, gts, fused):
        dec = [np.asarray(p, np.float32) for p in postprocess(*f, **cfg)]
        m = score.match_arms(dec, g, score.TOL)
        v = np.array([m["tp"], m["fp"], m["fn"]], float)
        tot += v; groups.setdefault(r["split_group_id"], np.zeros(3)); groups[r["split_group_id"]] += v
    p, rc, f1 = score.prf(*tot)
    return dict(precision=p, recall=rc, f1=f1, group_macro_f1=float(np.mean([score.prf(*x)[2] for x in groups.values()])))


results = []
for nt, mp, kpm in itertools.product(ntta, [float(x) for x in a.merge.split(",")], a.kp.split(",")):
    t = time.time()
    fused = [fuse_views([p[idx[v]] for v in VIEWS[nt]], mp, a.min_raw, kpm)[:2] for p in pv]
    confs = [float(x) for x in a.confs.split(",")]
    prepped = FE.prep(fused, min_conf=min(confs))
    best = None
    for c, dd in itertools.product(confs, [float(x) for x in a.dedup.split(",")]):
        cfg = dict(conf=c, dedup_px=dd, smooth=0, max_det=60)
        m = FE.evaluate(prepped, c, dd); res = dict(tta=nt, merge_px=mp, kp=kpm, **cfg, **m); results.append(res)
        if best is None or m["f1"] > best["f1"]:
            best = res
    print(f"tta {nt} merge {mp}: best", {k: round(v, 4) if isinstance(v, float) else v for k, v in best.items()},
          f"({time.time() - t:.0f}s)", flush=True)
results.sort(key=lambda x: -x["f1"])
(run / f"sweep_{a.tag}.json").write_text(json.dumps(results, indent=0))
b = results[0]
cfg = dict(weights=weights, imgsz=a.imgsz, iou=a.iou, end2end=bool(a.end2end), min_raw=a.min_raw, pad=a.pad, pad_mode=a.pad_mode,
           **{k: b[k] for k in ("tta", "merge_px", "kp", "conf", "dedup_px", "smooth", "max_det")})
(run / f"cfg_{a.tag}.json").write_text(json.dumps(cfg, indent=1))
fused = [fuse_views([p[idx[v]] for v in VIEWS[b["tta"]]], b["merge_px"], a.min_raw, b["kp"]) for p in pv]
preds = {r["uid"]: [np.asarray(p).round(3).tolist() for p in postprocess(*f, conf=b["conf"], dedup_px=b["dedup_px"], max_det=60)]
         for r, f in zip(rows, fused)}
(run / f"preds_{a.tag}.json").write_text(json.dumps(preds))
subprocess.run([sys.executable, str(PB / "harness/score.py"), "--pred", str(run / f"preds_{a.tag}.json"), "--split", "val",
                "--out", str(run / f"metrics_{a.tag}.json")], cwd=PB, check=True, stdout=subprocess.DEVNULL)
m = json.loads((run / f"metrics_{a.tag}.json").read_text())
print("OFFICIAL", a.tag, json.dumps({k: b[k] for k in ("tta", "merge_px", "kp", "conf", "dedup_px")}),
      json.dumps({k: m[k] for k in ("precision", "recall", "f1", "group_macro_f1", "chamfer_median_px")}), json.dumps(m["by_arm_count"]))
