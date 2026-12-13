#!/usr/bin/env python
"""Does the Viterbi path likelihood separate good from bad detections?  val only, single view.
    python rescore_diag.py cands.pt beta [thr]"""
import os, sys
from pathlib import Path
import numpy as np, torch
PB = Path("/workspace/pb")
sys.path.insert(0, str(PB / "core_snapshot")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from deepstarnoodles.evaluate_decode import _resample_polyline, chamfer  # noqa: E402
from common import load_rows, viterbi_decode  # noqa: E402
torch.set_num_threads(2)
D = torch.load(sys.argv[1], weights_only=False); beta = float(sys.argv[2]); thr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.6
v = D["views"][0] if "views" in D else D
rows = load_rows(PB / "data", "val")
S, MLP, MINLP, CH = [], [], [], []
for d, c, r in list(zip(v["raw"], v["cands"], rows))[::2]:
    keep = d["scores"] >= thr
    if not keep.any(): continue
    xy = c["xy"].float()[keep]; lp = c["logp"].float()[keep]; N, K, M, _ = xy.shape
    sel = viterbi_decode(xy, lp, beta)
    pk = xy.gather(2, sel[..., None, None].expand(N, K, 1, 2))[:, :, 0].numpy()
    slp = lp.gather(2, sel[..., None])[:, :, 0].numpy()
    gt = [np.asarray(g, np.float32) for g in r["arms_gt"]]
    for n in range(N):
        p = _resample_polyline(pk[n].astype(np.float32), spacing=2.0)
        CH.append(min(chamfer(p, g) for g in gt)); S.append(d["scores"][keep][n]); MLP.append(slp[n].mean()); MINLP.append(slp[n].min())
S, MLP, MINLP, CH = map(np.asarray, (S, MLP, MINLP, CH)); good = CH <= 8
def auc(x):
    o = np.argsort(x); r = np.empty(len(x)); r[o] = np.arange(len(x)); return (r[good].mean() - (good.sum() - 1) / 2) / (~good).sum()
print(f"n {len(S)} good {good.mean():.3f}  AUC score {auc(S):.3f} meanlogp {auc(MLP):.3f} minlogp {auc(MINLP):.3f}")
ref = np.median(MLP)
for g in (0.1, 0.2, 0.4, 0.8):
    print(f"  gamma {g}: AUC s*exp(g*(mlp-ref)) {auc(S * np.exp(g * (MLP - ref))):.3f}")
print("meanlogp median good/bad", np.median(MLP[good]), np.median(MLP[~good]))
