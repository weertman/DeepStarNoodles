#!/usr/bin/env python3
"""Where are missed arms lost? Per val GT arm: is there a proposal (top-48 peak) within 6 px of its mid point, does
any proposal's final curve match it (Chamfer <= 8 px), and is that proposal's score above tau? Split by no-tip
(published Hydra tip heat < 0.1) and length < 40 px.

    python diag_miss.py --ckpt final_head.pt --tau 0.35 --out diag_miss.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from fused0 import B, resample, arclen, bspline_basis, topk_peaks
from deepstarnoodles.dataset import _resample_polyline
from predictor import Predictor
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--tau", type=float, required=True); ap.add_argument("--out")
a = ap.parse_args()
torch.set_num_threads(12)
rows = hc.ROWS; pr = Predictor("cuda", ckpt=a.ckpt, tau=0.0); dev = pr.dev
B100 = torch.from_numpy(bspline_basis(100)).to(dev)
recs = []
with torch.no_grad():
    for i in range(0, len(rows), 16):
        b = rows[i:i + 16]
        x = torch.from_numpy(np.stack([np.asarray(Image.open(B / "data" / r["image"]).convert("RGB")) for r in b])).to(dev).permute(0, 3, 1, 2).float() / 255
        f, act, _ = pr.hydra.feats(x)
        fmap = torch.cat([f.float(), act], 1); hl = pr.head.heat(fmap)
        anc, hv = topk_peaks(hl, 48); m = torch.ones(anc.shape[:2], dtype=torch.bool, device=dev)
        st, sc = pr.head.curves(fmap, pr.head.ctx(fmap), anc, hv, m)
        pts = torch.einsum("pm,nkmc->nkpc", B100, st[-1]).cpu().numpy(); sc = torch.sigmoid(sc).cpu().numpy()
        anc = anc.cpu().numpy(); heat = torch.sigmoid(hv).cpu().numpy()
        for k, r in enumerate(b):
            tip = torch.sigmoid(torch.load(hc.SPLITS["val"][1] / f"{r['uid']}.pt")["raw"][9].float()).numpy()
            dd = [_resample_polyline(p.astype(np.float32), 2.0).astype(float) for p in pts[k]]
            for g in r["arms_gt"]:
                g = np.asarray(g, float); mid = resample(g, 3)[1]
                x_, y_ = int(round(g[-1, 0])), int(round(g[-1, 1]))
                th = float(tip[max(0, y_ - 3):y_ + 4, max(0, x_ - 3):x_ + 4].max())
                dmid = np.linalg.norm(anc[k] - mid, axis=1)
                C = np.array([0.5 * (cKDTree(g).query(p)[0].mean() + cKDTree(p).query(g)[0].mean()) for p in dd])
                good = C <= 8
                recs.append(dict(notip=th < 0.1, short=arclen(g) < 40, anchor6=bool((dmid <= 6).any()),
                                 best_heat_near=float(heat[k][dmid <= 6].max()) if (dmid <= 6).any() else 0.0,
                                 any_curve8=bool(good.any()), any_curve8_scored=bool((good & (sc[k] >= a.tau)).any()),
                                 best_score_good=float(sc[k][good].max()) if good.any() else 0.0))
out = {}
for name, sel in [("all", lambda r: True), ("notip", lambda r: r["notip"]), ("short40", lambda r: r["short"]), ("tip_ok", lambda r: not r["notip"])]:
    s = [r for r in recs if sel(r)]
    out[name] = dict(n=len(s), anchor_within6=round(np.mean([r["anchor6"] for r in s]), 4),
                     some_proposal_curve_within8=round(np.mean([r["any_curve8"] for r in s]), 4),
                     that_curve_score_ge_tau=round(np.mean([r["any_curve8_scored"] for r in s]), 4),
                     median_best_score_of_good_curve=round(float(np.median([r["best_score_good"] for r in s if r["any_curve8"]])), 3))
print(json.dumps(out, indent=1))
if a.out:
    Path(a.out).write_text(json.dumps(out, indent=1))
