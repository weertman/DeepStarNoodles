#!/usr/bin/env python3
"""Dump one checkpoint's val candidates (100-pt curves, score, pairwise 32-pt Chamfer) for decode-rule sweeps.
    python dumpcands.py --ckpt ../best/r2d_ft_ctrl_ep008.pt --out ../runs/x_cands.npz"""
import argparse, sys, pickle
from pathlib import Path
import numpy as np, torch
from PIL import Image
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from net import FusedNet, net_kwargs, bspline_basis
from data import B
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
dev = torch.device("cuda"); torch.set_num_threads(8)
sd = torch.load(a.ckpt, map_location="cpu", weights_only=False); ar = sd["args"]
net = FusedNet(ar["trunk"], pretrained=False, **net_kwargs(ar)); net.load_state_dict(sd["model"]); net.to(dev).eval()
rows = hc.ROWS
B100 = torch.from_numpy(bspline_basis(100)).to(dev); B32 = torch.from_numpy(bspline_basis(32)).to(dev)
P, S_, Cc = [], [], []
with torch.no_grad():
    for i in range(0, len(rows), 8):
        x = torch.from_numpy(np.stack([np.asarray(Image.open(B / "data" / r["image"]).convert("RGB")) for r in rows[i:i + 8]])).to(dev).permute(0, 3, 1, 2).float() / 255
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, _, ctrl, sc = net.infer(x)
        N, K = sc.shape
        p32 = torch.einsum("pm,nkmc->nkpc", B32, ctrl)
        D = torch.cdist(p32.reshape(N, K * 32, 2), p32.reshape(N, K * 32, 2)).reshape(N, K, 32, K, 32); mm = D.min(4).values.mean(2)
        P += list(torch.einsum("pm,nkmc->nkpc", B100, ctrl).cpu().numpy()); S_ += list(sc.float().cpu().numpy()); Cc += list((0.5 * (mm + mm.transpose(1, 2))).cpu().numpy())
pickle.dump(dict(uids=[r["uid"] for r in rows], P=P, S=S_, C=Cc), open(a.out, "wb"))
print("wrote", a.out)
