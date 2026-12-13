"""Distance from detected keypoints (score >= thr) to the nearest GT arm point, per raw.pkl; checks scale/offset bugs."""
import json, pickle, sys, numpy as np
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
raw = pickle.load(open(sys.argv[1], "rb")); thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3
ds, n, offs = [], [], []
for r, q in zip(rows[:100], raw[:100]):
    G = np.concatenate([np.asarray(g) for g in r["arms_gt"]])
    ok = (q[..., 2] >= thr) & (q[..., 0] >= 0)
    P = q[ok][:, :2]
    n.append(len(P))
    if len(P):
        d = np.linalg.norm(P[:, None] - G[None], axis=2); j = d.argmin(1)
        ds += list(d.min(1)); offs += list(G[j] - P)
print("kpts/crop", np.mean(n), "median dist", np.median(ds), "frac<5px", np.mean(np.array(ds) < 5), "mean offset", np.mean(offs, 0))
