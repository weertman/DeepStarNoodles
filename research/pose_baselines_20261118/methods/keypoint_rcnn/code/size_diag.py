"""F1 of a val prediction file by star size (extent of the GT arms) and by arm length.  venv python, from methods/keypoint_rcnn."""
import json, sys
import numpy as np
sys.path.insert(0, "/workspace/pb/core_snapshot")
from deepstarnoodles.evaluate_decode import match_arms
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
pred = json.load(open(sys.argv[1]))
bins = [0, 100, 150, 200, 250, 300, 400, 600]; acc = np.zeros((len(bins), 3)); nc = np.zeros(len(bins), int)
for r in rows:
    gt = [np.asarray(x, np.float32) for x in r["arms_gt"]]; allp = np.concatenate(gt)
    ext = float(max(np.ptp(allp[:, 0]), np.ptp(allp[:, 1])))
    b = np.searchsorted(bins, ext) - 1
    dec = [np.asarray(d, np.float32).reshape(-1, 2) for d in pred[r["uid"]]]
    m = match_arms([d for d in dec if len(d) >= 2], gt, 8.0)
    acc[b] += [m["tp"], m["fp"], m["fn"]]; nc[b] += 1
for i in range(len(bins) - 1):
    tp, fp, fn = acc[i]
    if nc[i]: print(f"star extent {bins[i]:3d}-{bins[i+1]:3d} px: crops {nc[i]:3d} arms {int(tp+fn):4d} P {tp/max(tp+fp,1):.3f} R {tp/max(tp+fn,1):.3f} F1 {2*tp/max(2*tp+fp+fn,1):.3f}  fn {int(fn)} fp {int(fp)}")
