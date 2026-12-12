"""Viterbi re-decoding of one view of a dump_cands.py file (shared by redecode.py-style scripts)."""
import torch
from common import viterbi_decode, rescore


def decode(d, c, beta, gamma=0.0):
    d = dict(d); xy = c["xy"].float(); N, K, M, _ = xy.shape
    if N:
        sel = viterbi_decode(xy, c["logp"].float(), beta)
        pk = xy.gather(2, sel[..., None, None].expand(N, K, 1, 2))[:, :, 0].numpy()
        kp = d["keypoints"].copy(); kp[..., :2] = pk; d["keypoints"] = kp
        d["keypoints_scores"] = c["logp"].float().gather(2, sel[..., None])[:, :, 0].numpy()
        d = rescore(d, gamma)
    return d
