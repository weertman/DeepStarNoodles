#!/usr/bin/env python
"""Re-decode keypoints of a dump_cands.py file with Viterbi smoothing beta (per view), then fuse flip views
(common.fuse_views) -> raw-detections file for sweep.py.
    python redecode.py cands.pt out_raw.pt beta [n_views_to_use 1] [fuse_dist 10] [gamma 0] [count_pow 1]"""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import viterbi_decode, fuse_views, rescore  # noqa: E402
torch.set_num_threads(2)
D = torch.load(sys.argv[1], weights_only=False); beta = float(sys.argv[3])
nv = int(sys.argv[4]) if len(sys.argv) > 4 else 1; fd = float(sys.argv[5]) if len(sys.argv) > 5 else 10.0
gamma = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
cp = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0   # round 8: fused score = mean x (n_views_seen / n_views)^cp
views = D["views"] if "views" in D else [D]


def decode(d, c):
    d = dict(d); xy = c["xy"].float(); N, K, M, _ = xy.shape
    if N:
        sel = viterbi_decode(xy, c["logp"].float(), beta)
        pk = xy.gather(2, sel[..., None, None].expand(N, K, 1, 2))[:, :, 0].numpy()
        kp = d["keypoints"].copy(); kp[..., :2] = pk; d["keypoints"] = kp
        d["keypoints_scores"] = c["logp"].float().gather(2, sel[..., None])[:, :, 0].numpy()
        d = rescore(d, gamma)
    return d


dec = [[decode(d, c) for d, c in zip(v["raw"], v["cands"])] for v in views[:nv]]
out = dec[0] if nv == 1 else [fuse_views([dv[i] for dv in dec], fd, count_pow=cp) for i in range(len(dec[0]))]
torch.save(out, sys.argv[2]); print("saved", len(out))
