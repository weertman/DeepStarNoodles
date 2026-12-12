"""Classify unmatched GT arms by cause using cached raw assemblies (val):
filtered (one assembly covers it but post-proc dropped it / it is partial), fragmented (>=2 assemblies),
mixed (its assembly also holds points on other arms), undetected (<3 keypoints near it)."""
import json, pickle, sys, collections, numpy as np
sys.path.insert(0, "/workspace/pb/methods/dlc/code"); sys.path.insert(0, "/workspace/pb/core_snapshot")
from predictor import poses_to_arms
from deepstarnoodles.evaluate_decode import match_arms
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
raw = pickle.load(open(sys.argv[1], "rb")); pp = json.loads(open(sys.argv[2]).read())
near = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
C = collections.Counter(); K = None
for r, q in zip(rows, raw):
    K = q.shape[1]
    arms = [a.astype(np.float32) for a, _ in poses_to_arms(q, **pp)]
    gt = [np.asarray(g, np.float32) for g in r["arms_gt"]]
    m = match_arms(arms, gt, 8.0); mg = {j for _, j, _ in m["matches"]}
    ok = np.isfinite(q[..., 0]) & (q[..., 2] >= 0.02) & (q[..., 0] >= 0)
    pts = [(i, k, q[i, k, :2]) for i in range(len(q)) for k in range(K) if ok[i, k]]
    if not pts:
        C["undetected"] += len(gt) - len(mg); continue
    P = np.array([p for _, _, p in pts]); ids = np.array([i for i, _, _ in pts])
    # nearest gt arm for every keypoint
    dmin = np.stack([np.linalg.norm(P[:, None] - g[None], axis=2).min(1) for g in gt], 1)
    owner = np.where(dmin.min(1) < near, dmin.argmin(1), -1)
    for j in range(len(gt)):
        if j in mg:
            continue
        sel = owner == j
        n = sel.sum()
        if n < 3:
            C["undetected(<3 kp near)"] += 1; continue
        asm = collections.Counter(ids[sel])
        top, cnt = asm.most_common(1)[0]
        others = (owner[ids == top] != j).sum()
        if len(asm) >= 2 and cnt < 0.75 * n:
            C["fragmented"] += 1
        elif others >= 2:
            C["mixed(assembly spans arms)"] += 1
        else:
            C["single assembly, partial/filtered"] += 1
tot = sum(C.values()); print("FN", tot, {k: f"{v} ({v/tot:.2f})" for k, v in C.most_common()})
