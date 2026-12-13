#!/usr/bin/env python3
"""What are the false positives (no NMS, score >= tau)? duplicate = within 8 px (Chamfer) of a GT arm that another,
higher-scored prediction already matched; junk = no GT within 8 px. Split by proposal type (anchor / tip).
Also: for each GT arm with >= 2 good curves, is the best-scored one also the best-localised?

    python fp_breakdown.py --ckpt ../runs/y2_yolo_q4/ep003.pt --tau 0.2
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from net import FusedNet, net_kwargs, bspline_basis
from data import B
from deepstarnoodles.dataset import _resample_polyline

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--tau", type=float, required=True); ap.add_argument("--out"); ap.add_argument("--ktip", type=int, default=-1)
a = ap.parse_args()
dev = torch.device("cuda")
sd = torch.load(a.ckpt, map_location="cpu", weights_only=False); ar = sd["args"]
net = FusedNet(ar["trunk"], pretrained=False, **net_kwargs(ar))
net.load_state_dict(sd["model"]); net.to(dev).eval()
if a.ktip >= 0:
    net.Ktip = a.ktip
B100 = torch.from_numpy(bspline_basis(100)).to(dev)
rows = hc.ROWS
cnt = dict(tp_anchor=0, tp_tip=0, dup_anchor=0, dup_tip=0, junk_anchor=0, junk_tip=0)
rank_ok = []
for i in range(0, len(rows), 16):
    b = rows[i:i + 16]
    x = torch.from_numpy(np.stack([np.asarray(Image.open(B / "data" / r["image"]).convert("RGB")) for r in b])).to(dev).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        p4, p8, raw18, al = net.dense(x)
        maps, ctx, _ = net.arm_inputs(p4, p8, raw18, al)
        anc, hv, pt = net.proposals(al, raw18)
        st, sc = net.arm(maps, ctx, anc, hv, pt, torch.ones(anc.shape[:2], dtype=torch.bool, device=dev))
    pts = torch.einsum("pm,nkmc->nkpc", B100, st[-1].float()).cpu().numpy(); sc = torch.sigmoid(sc.float()).cpu().numpy(); pt = pt.cpu().numpy()
    for k, r in enumerate(b):
        g = [np.asarray(q, float) for q in r["arms_gt"]]
        dd = [_resample_polyline(p.astype(np.float32), 2.0).astype(float) for p in pts[k]]
        C = np.array([[0.5 * (cKDTree(q).query(p)[0].mean() + cKDTree(p).query(q)[0].mean()) for q in g] for p in dd]).reshape(len(dd), len(g))
        for j in range(len(g)):
            good = np.nonzero(C[:, j] <= 8)[0]
            if len(good) >= 2:
                rank_ok.append(int(good[np.argmax(sc[k][good])] == good[np.argmin(C[good, j])]))
        order = [int(q) for q in np.argsort(-sc[k]) if sc[k][q] >= a.tau]
        used = set()
        for q in order:
            typ = "tip" if pt[k, q] > 0 else "anchor"
            if len(g) == 0 or C[q].min() > 8:
                cnt[f"junk_{typ}"] += 1; continue
            cand = [j for j in np.argsort(C[q]) if C[q, j] <= 8 and j not in used]
            if cand:
                used.add(cand[0]); cnt[f"tp_{typ}"] += 1
            else:
                cnt[f"dup_{typ}"] += 1
res = dict(ckpt=a.ckpt, tau=a.tau, **cnt, best_score_is_best_localised=round(float(np.mean(rank_ok)), 4), n_multi=len(rank_ok))
print(json.dumps(res))
if a.out:
    Path(a.out).write_text(json.dumps(res, indent=1))
