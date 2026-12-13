"""Error breakdown for cached raw DLC outputs on val: arm counts, keypoints per assembly, FN geometry."""
import json, pickle, sys, numpy as np
sys.path.insert(0, "/workspace/pb/methods/dlc/code"); sys.path.insert(0, "/workspace/pb/core_snapshot")
from predictor import poses_to_arms
from deepstarnoodles.evaluate_decode import match_arms, chamfer, _resample_polyline
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
raw = pickle.load(open(sys.argv[1], "rb"))
pp = json.loads(sys.argv[2]) if len(sys.argv) > 2 else dict(pthr=0.25, min_kpts=4, smooth=2, extend_base=True, ring_px=8.0)
npred = []; ngt = []; nk = []; fn_near = []; fp_near = []; base_err = []; tip_err = []
for r, q in zip(rows, raw):
    ok = (q[..., 2] >= pp["pthr"]) & (q[..., 0] >= 0)
    nk += list(ok.sum(1)[ok.sum(1) > 0])
    arms = [a.astype(np.float32) for a, _ in poses_to_arms(q, **pp)]
    gt = [np.asarray(g, np.float32) for g in r["arms_gt"]]
    m = match_arms(arms, gt, 8.0)
    npred.append(len(arms)); ngt.append(len(gt))
    mg = {j for _, j, _ in m["matches"]}; md = {i for i, _, _ in m["matches"]}
    for i, j, _ in m["matches"]:
        base_err.append(np.linalg.norm(arms[i][0] - gt[j][0])); tip_err.append(np.linalg.norm(arms[i][-1] - gt[j][-1]))
    for j, g in enumerate(gt):
        if j not in mg:
            cs = [chamfer(_resample_polyline(a, 2.0), g) for a in arms]
            fn_near.append(min(cs) if cs else 999)
    for i, a in enumerate(arms):
        if i not in md:
            cs = [chamfer(_resample_polyline(a, 2.0), g) for g in gt]
            fp_near.append(min(cs) if cs else 999)
npred = np.array(npred); ngt = np.array(ngt)
print("pred/crop %.2f gt/crop %.2f; crops under %.2f over %.2f" % (npred.mean(), ngt.mean(), (npred < ngt).mean(), (npred > ngt).mean()))
print("kpts per assembly (>=pthr) hist", np.bincount(nk).tolist())
fn = np.array(fn_near); fp = np.array(fp_near)
print("FN %d nearest-pred chamfer pctl10/25/50/75" % len(fn), np.percentile(fn, [10, 25, 50, 75]).round(1).tolist(), "frac 8-16px %.3f" % ((fn < 16).mean()))
print("FP %d nearest-gt chamfer pctl10/25/50/75" % len(fp), np.percentile(fp, [10, 25, 50, 75]).round(1).tolist(), "frac 8-16px %.3f" % ((fp < 16).mean()))
print("matched base err median %.1f tip err median %.1f" % (np.median(base_err), np.median(tip_err)))
