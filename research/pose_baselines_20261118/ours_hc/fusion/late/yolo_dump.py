"""Dump YOLO26s-pose base candidates (raw conf >= LOW, before the base post-processing) with keypoint confidences.

usage (yolo_venv): yolo_dump.py LABELS.jsonl OUT.pkl [--low 0.05] [--batch 8]
Per crop: dict(score (N,), kpts (N,12,2), kconf (N,12), box (N,4), base_keep (N,) bool = in the frozen base output).
The base output is reproduced by applying the frozen postprocess (conf 0.4, dedup 7 px, rel_b 0) to these candidates:
lowering the network's conf threshold only appends lower-score boxes (greedy NMS by score, max_det 60), so the
higher-score boxes are unchanged.
"""
import sys, json, pickle, argparse, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
F = Path("$CAMPAIGN/methods/yolo_pose/final")
sys.path.insert(0, str(F))
import predictor as yp

ap = argparse.ArgumentParser(); ap.add_argument("labels"); ap.add_argument("out")
ap.add_argument("--low", type=float, default=0.05); ap.add_argument("--batch", type=int, default=8)
a = ap.parse_args()
cfg = json.load(open(F / "config_base.json")); cfg["weights"] = str(F / cfg["weights"])
torch.set_num_threads(8)
P = yp.Predictor("cuda", **cfg)
P.kw["conf"] = a.low
rows = [json.loads(l) for l in open(a.labels)]; root = Path(a.labels).parent
out, t_net = {}, 0.0
for i in range(0, len(rows), a.batch):
    rb = rows[i:i + a.batch]
    ims = [np.asarray(Image.open(root / r["image"]).convert("RGB")) for r in rb]
    canv = [np.pad(im, ((P.pad, P.pad), (P.pad, P.pad), (0, 0)), constant_values=114) for im in ims]
    torch.cuda.synchronize(); t = time.perf_counter()
    with torch.inference_mode():
        res = P.model.predict([c[..., ::-1] for c in canv], **P.kw)
    torch.cuda.synchronize(); t_net += time.perf_counter() - t
    for r, R in zip(rb, res):
        if R.keypoints is not None and R.boxes is not None and len(R.boxes):
            sc = R.boxes.conf.float().cpu().numpy(); xy = R.keypoints.xy.float().cpu().numpy() - P.pad
            kc = R.keypoints.conf.float().cpu().numpy(); bx = R.boxes.xyxy.float().cpu().numpy() - P.pad
        else:
            sc, xy, kc, bx = np.zeros(0), np.zeros((0, 12, 2)), np.zeros((0, 12)), np.zeros((0, 4))
        # reproduce frozen base post-processing and flag kept candidates
        kept = yp.postprocess(sc, xy, **P.post)
        keep = np.zeros(len(sc), bool)
        for k in kept:
            j = [q for q in range(len(sc)) if not keep[q] and np.array_equal(xy[q].astype(np.float64), k)]
            keep[j[0]] = True
        out[r["uid"]] = dict(score=sc, kpts=xy, kconf=kc, box=bx, base_keep=keep)
pickle.dump(out, open(a.out, "wb"))
n = sum(len(v["score"]) for v in out.values()); nk = sum(v["base_keep"].sum() for v in out.values())
print(a.labels, "crops", len(out), "cands", n, "base kept", int(nk), "net s", round(t_net, 1), flush=True)
