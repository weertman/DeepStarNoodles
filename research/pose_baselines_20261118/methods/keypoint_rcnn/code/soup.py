#!/usr/bin/env python
"""Round 9: uniform weight average ("model soup", Wortsman et al. 2022) of checkpoints that share an initialisation
(fine-tunes of e10's epoch-32 weights).  Floating tensors are averaged; others (e.g. num_batches_tracked) are taken
from the first; cfg from the first.  --K k: first map every checkpoint's keypoint predictor to k keypoints by linear
interpolation in arc length (same rule as common.load_resume), so K 12 and K 16 fine-tunes can be mixed.
    python soup.py out.pt a.pt b.pt [c.pt ...] [--K 12]"""
import sys
import torch
args = sys.argv[1:]; K = None
if "--K" in args:
    i = args.index("--K"); K = int(args[i + 1]); del args[i:i + 2]
out, ins = args[0], args[1:]
KW = "roi_heads.keypoint_predictor.kps_score_lowres.weight"; KB = KW[:-6] + "bias"


def to_k(sd, K):
    K0 = sd[KW].shape[1]
    if K is None or K0 == K:
        return sd
    t = torch.linspace(0, K0 - 1, K); lo = t.floor().long().clamp(max=K0 - 2); f = t - lo
    sd = dict(sd)
    sd[KW] = sd[KW][:, lo] * (1 - f)[None, :, None, None] + sd[KW][:, lo + 1] * f[None, :, None, None]
    sd[KB] = sd[KB][lo] * (1 - f) + sd[KB][lo + 1] * f
    return sd


cks = [torch.load(p, map_location="cpu", weights_only=False) for p in ins]
sds = [to_k(c["model"], K) for c in cks]
sd = {}
for k, v in sds[0].items():
    sd[k] = torch.stack([s[k].float() for s in sds]).mean(0).to(v.dtype) if v.is_floating_point() else v
cfg = dict(cks[0]["cfg"])
if K is not None:
    cfg["K"] = K
torch.save({"model": sd, "cfg": cfg, "epoch": -1, "soup": ins}, out)
print("soup of", len(ins), "K", K, "->", out)
