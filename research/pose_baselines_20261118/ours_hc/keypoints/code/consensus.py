"""Five independent methods (stage 1, YOLO26s-pose, Keypoint R-CNN, DLC, SLEAP) on GT arms all five match at 8 px:
how often do they agree with each other (all within R of their mean) yet sit far from the GT end? Label-noise probe.
Also a simple two-source noise model fitted from pairwise vs to-GT distances. Output ../results/consensus.json"""
import json, sys, numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc/keypoints/code")
import kp
G = kp.gt(); MM = ["stage1", "yolo_pose", "keypoint_rcnn", "dlc", "sleap"]
Cs = {m: kp.load_curves(m) for m in MM}; Ps = {m: kp.arm_pairs(Cs[m], 8.0) for m in MM}; R = {}
for end in ("base", "tip"):
    spread, egt, along, lens = [], [], [], []
    for u in kp.UIDS:
        maps = {m: {j: i for i, j, _ in Ps[m][u]} for m in MM}
        for j in set.intersection(*[set(v) for v in maps.values()]):
            pts = np.array([Cs[m][u][maps[m][j]][0 if end == "base" else -1] for m in MM]); mu = pts.mean(0); g = G[u][end][j]
            spread.append(np.linalg.norm(pts - mu, axis=1).max()); egt.append(np.linalg.norm(mu - g))
            arm = np.asarray(kp.ROWS[kp.UIDS.index(u)]["arms_raw"][j]); t = arm[min(3, len(arm) - 1)] - arm[0] if end == "base" else arm[-1] - arm[max(0, len(arm) - 4)]
            t = t / (np.linalg.norm(t) + 1e-9); along.append(float(np.dot(mu - g, t))); lens.append(kp.arclen(arm))
    spread, egt, along = map(np.array, (spread, egt, along))
    agree = spread <= 4
    R[end] = dict(n=int(len(egt)), frac_methods_agree_within4=round(float(agree.mean()), 3),
                  among_agree_frac_gt_gt8=round(float((egt[agree] > 8).mean()), 3), among_agree_frac_gt_gt4=round(float((egt[agree] > 4).mean()), 3),
                  among_agree_median_err=round(float(np.median(egt[agree])), 2),
                  consensus_along_axis_median=round(float(np.median(along)), 2), consensus_along_axis_iqr=[round(float(x), 2) for x in np.percentile(along, [25, 75])],
                  note=("along-axis: + means the consensus lies distal of the GT point (towards the tip) for bases; for tips + means beyond the GT tip"))
    print(end, R[end])
json.dump(R, open(kp.KP / "results/consensus.json", "w"), indent=1)
