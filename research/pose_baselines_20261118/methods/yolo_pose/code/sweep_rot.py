#!/usr/bin/env python3
"""Rotation TTA sweep on val. Reuses the cached 8 dihedral raw views of sweep_tta.py and adds rotated views
(postproc.ROT8: 45 + k*90 deg, with and without a mirror; extra angles via --angles), cached in rawrot_*.pkl.
For each view set x merge radius it fuses (postproc.fuse_views), sweeps conf x dedup with the fast evaluator,
and scores the overall best with the official scorer.

    python sweep_rot.py --exp e012 --sets f4,f4r4,16 --merge 4,5,6 --tag rot
"""
import argparse, importlib.util, itertools, json, pickle, subprocess, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from postproc import postprocess, VIEWS, ROT8, fuse_views  # noqa: E402
from predictor import Predictor  # noqa: E402
from fasteval import FastEval  # noqa: E402

PB = Path("/workspace/pb"); ROOT = PB / "methods/yolo_pose"
spec = importlib.util.spec_from_file_location("score", PB / "harness/score.py")
score = importlib.util.module_from_spec(spec); spec.loader.exec_module(score)

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True); ap.add_argument("--weights"); ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--iou", type=float, default=0.7); ap.add_argument("--min_raw", type=float, default=0.01)
ap.add_argument("--tag", default="rot"); ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--angles", default="", help="extra rotation angles (deg, no mirror), e.g. 22.5,67.5")
ap.add_argument("--sets", default="4,f4r4,8,16")
ap.add_argument("--dih_cache", help="8-view dihedral cache to combine with (e.g. a pad-64 one); default the unpadded rawviews pkl")
ap.add_argument("--dih_pad", type=int, default=0, help="pad of --dih_cache, written into the cfg")
ap.add_argument("--merge", default="4,5,6"); ap.add_argument("--dedup", default="6,7,8,9")
ap.add_argument("--confs", default="0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55")
a = ap.parse_args()
run = ROOT / "runs" / a.exp
weights = a.weights or str(run / "weights/best.pt")
stem = Path(weights).stem
rows = [json.loads(l) for l in open(PB / "data/val.jsonl")]
images = [np.asarray(Image.open(PB / "data" / r["image"]).convert("RGB")) for r in rows]

extra = [("r", float(x), 0) for x in a.angles.split(",") if x]
need_rot = ROT8 + extra
pred = None


def get_views(cache, views):
    global pred
    have = pickle.loads(cache.read_bytes()) if cache.exists() else None
    if have is not None and set(views) <= set(have["views"]):
        return have
    have = have or {"views": [], "pv": [[] for _ in images]}
    todo = [v for v in views if v not in have["views"]]
    if pred is None:
        pred = Predictor("cuda", weights=weights, imgsz=a.imgsz, conf=0.01, raw_conf=a.min_raw, iou=a.iou, max_det=60,
                         end2end=False)
    t = time.time()
    for v in todo:
        for i in range(0, len(images), a.batch):
            for j, out in enumerate(pred.raw_views(images[i:i + a.batch], [v])):
                have["pv"][i + j].append(out[0])
        have["views"].append(v)
        print(f"view {v}: {time.time() - t:.0f}s", flush=True)
    cache.write_bytes(pickle.dumps(have))
    return have


dih_cache = Path(a.dih_cache) if a.dih_cache else run / f"rawviews_{stem}_{a.imgsz}_{a.iou}_{a.min_raw}.pkl"
if dih_cache.exists():
    dih = {"views": VIEWS[8], "pv": pickle.loads(dih_cache.read_bytes())}
else:
    dih = get_views(run / f"rawdih_{stem}.pkl", VIEWS[8])
rot = get_views(run / f"rawrot_{stem}_{a.imgsz}.pkl", need_rot)
allv = list(dih["views"]) + list(rot["views"])
pv = [list(d) + list(r) for d, r in zip(dih["pv"], rot["pv"])]
idx = {v: i for i, v in enumerate(allv)}
SETS = dict(VIEWS)
if extra:
    SETS["f4r4x"] = VIEWS["f4r4"] + extra
    SETS["16x"] = VIEWS[16] + extra
FE = FastEval(rows)
confs = [float(x) for x in a.confs.split(",")]
results = []
for sname, mp in itertools.product(a.sets.split(","), [float(x) for x in a.merge.split(",")]):
    key = int(sname) if sname.isdigit() else sname
    views = SETS[key]; t = time.time()
    fused = [fuse_views([p[idx[v]] for v in views], mp, a.min_raw, "mean")[:2] for p in pv]
    prepped = FE.prep(fused, min_conf=min(confs))
    best = None
    for c, dd in itertools.product(confs, [float(x) for x in a.dedup.split(",")]):
        m = FE.evaluate(prepped, c, dd)
        res = dict(tta=key, merge_px=mp, conf=c, dedup_px=dd, **m); results.append(res)
        if best is None or m["f1"] > best["f1"]:
            best = res
    print(f"set {sname} ({len(views)} views) merge {mp}:", {k: round(v, 4) if isinstance(v, float) else v for k, v in best.items()},
          f"({time.time() - t:.0f}s)", flush=True)
results.sort(key=lambda x: -x["f1"])
(run / f"sweep_{a.tag}.json").write_text(json.dumps(results, indent=0))
b = results[0]
views = SETS[b["tta"]]
cfg = dict(weights=weights, imgsz=a.imgsz, iou=a.iou, end2end=False, min_raw=a.min_raw, pad=a.dih_pad, tta=b["tta"], merge_px=b["merge_px"],
           kp="mean", conf=b["conf"], dedup_px=b["dedup_px"], smooth=0, max_det=60)
(run / f"cfg_{a.tag}.json").write_text(json.dumps(cfg, indent=1))
fused = [fuse_views([p[idx[v]] for v in views], b["merge_px"], a.min_raw, "mean") for p in pv]
preds = {r["uid"]: [np.asarray(p).round(3).tolist() for p in postprocess(*f, conf=b["conf"], dedup_px=b["dedup_px"], max_det=60)]
         for r, f in zip(rows, fused)}
(run / f"preds_{a.tag}.json").write_text(json.dumps(preds))
subprocess.run([sys.executable, str(PB / "harness/score.py"), "--pred", str(run / f"preds_{a.tag}.json"), "--split", "val",
                "--out", str(run / f"metrics_{a.tag}.json")], cwd=PB, check=True, stdout=subprocess.DEVNULL)
m = json.loads((run / f"metrics_{a.tag}.json").read_text())
print("OFFICIAL", a.tag, json.dumps({k: b[k] for k in ("tta", "merge_px", "conf", "dedup_px")}),
      json.dumps({k: m[k] for k in ("precision", "recall", "f1", "group_macro_f1", "chamfer_median_px")}), json.dumps(m["by_arm_count"]))
