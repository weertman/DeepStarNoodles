"""For GT arms missed with a prediction at Chamfer 8-16 px: which part of the GT arm is uncovered
(base / middle / tip thirds), and pred->gt vs gt->pred halves of the Chamfer."""
import json, pickle, sys, numpy as np
sys.path.insert(0, "/workspace/pb/methods/dlc/code"); sys.path.insert(0, "/workspace/pb/core_snapshot")
from predictor import poses_to_arms
from deepstarnoodles.evaluate_decode import match_arms, _resample_polyline
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
raw = pickle.load(open(sys.argv[1], "rb")); pp = json.loads(open(sys.argv[2]).read())
unc = []; halves = []; trunc_tip = 0; trunc_base = 0; n = 0; plen = []
for r, q in zip(rows, raw):
    arms = [a.astype(np.float32) for a, _ in poses_to_arms(q, **pp)]
    gt = [np.asarray(g, np.float32) for g in r["arms_gt"]]
    m = match_arms(arms, gt, 8.0); mg = {j for _, j, _ in m["matches"]}; md = {i for i, _, _ in m["matches"]}
    rs = [_resample_polyline(a, 2.0) for a in arms]
    for j, g in enumerate(gt):
        if j in mg or not arms:
            continue
        best = None
        for i, a in enumerate(rs):
            d = np.linalg.norm(a[:, None] - g[None], axis=2)
            c = 0.5 * (d.min(1).mean() + d.min(0).mean())
            if best is None or c < best[0]:
                best = (c, i, d)
        c, i, d = best
        if not 8 < c < 16:
            continue
        n += 1
        gcov = d.min(0)  # per gt point distance to pred
        t = np.linspace(0, 1, len(g))
        unc.append([(gcov[(t >= lo) & (t < hi + 1e-9)] > 8).mean() for lo, hi in ((0, 1/3), (1/3, 2/3), (2/3, 1))])
        halves.append([d.min(1).mean(), d.min(0).mean()])
        trunc_tip += np.linalg.norm(rs[i][-1] - g[-1]) > 12
        trunc_base += np.linalg.norm(rs[i][0] - g[0]) > 12
        plen.append(i in md)
print("near-miss GT arms", n, "uncovered frac base/mid/tip third", np.mean(unc, 0).round(3).tolist())
print("mean pred->gt %.1f gt->pred %.1f" % tuple(np.mean(halves, 0)), "tip off>12px %.2f base off>12px %.2f" % (trunc_tip / n, trunc_base / n),
      "pred also unmatched %.2f" % (1 - np.mean(plen)))
