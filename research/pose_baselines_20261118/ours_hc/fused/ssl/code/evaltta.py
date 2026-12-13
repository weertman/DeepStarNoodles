#!/usr/bin/env python3
"""Two-view test-time fusion on val for one checkpoint: the crop and a transformed copy (hflip | rot180) go through the
network as one batch; the second view's curves are mapped back; every curve is paired with its nearest curve from the
other view (Chamfer <= --pair px): fused control points = mean of the pair, fused score = mean of the two scores
(an unpaired curve keeps its geometry and gets score * --solo). Then tau + built-in NMS as usual. Paper matcher at 4/8 px.

    python evaltta.py --ckpt ../best/r2d_ft_ctrl_ep008.pt --views hflip,rot180 --out ../runs/x.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from net import FusedNet, net_kwargs, bspline_basis
from data import B

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--views", default="none,hflip,rot180"); ap.add_argument("--pair", default="4,8"); ap.add_argument("--solo", default="0.5")
ap.add_argument("--taus", default="0.17,0.19,0.21,0.23,0.25,0.27,0.29,0.31"); ap.add_argument("--nms", default="5"); ap.add_argument("--ktip", type=int, default=16)
a = ap.parse_args()
torch.set_num_threads(8); dev = torch.device("cuda")
sd = torch.load(a.ckpt, map_location="cpu", weights_only=False); ar = sd["args"]
net = FusedNet(ar["trunk"], pretrained=False, **net_kwargs(ar)); net.load_state_dict(sd["model"]); net.to(dev).eval(); net.Ktip = a.ktip
rows = hc.ROWS
imgs = np.stack([np.asarray(Image.open(B / "data" / r["image"]).convert("RGB")) for r in rows])
B100 = torch.from_numpy(bspline_basis(100)).to(dev); B32 = torch.from_numpy(bspline_basis(32)).to(dev)


def cham(p, q):
    """p (N,K,32,2), q (N,L,32,2) -> (N,K,L) symmetric mean-NN Chamfer."""
    N, K, P_, _ = p.shape; L = q.shape[1]
    D = torch.cdist(p.reshape(N, K * P_, 2), q.reshape(N, L * P_, 2)).reshape(N, K, P_, L, P_)
    return 0.5 * (D.min(4).values.mean(2) + D.min(2).values.mean(3))


def nms_keep(sc, C, tau, r):
    keep = sc >= tau
    if r <= 0:
        return keep
    order = np.argsort(-np.where(keep, sc, -1)); alive = keep.copy()
    for ii, i in enumerate(order):
        if not alive[i]:
            continue
        for j in order[ii + 1:]:
            if alive[j] and C[i, j] <= r:
                alive[j] = False
    return alive


def run(x):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, _, ctrl, sc = net.infer(x)
    return ctrl.float(), sc.float()


res = []
for view in a.views.split(","):
    ctrls, scs = [], []
    with torch.no_grad():
        for i in range(0, len(rows), 16):
            x = torch.from_numpy(imgs[i:i + 16]).to(dev).permute(0, 3, 1, 2).float() / 255
            c0, s0 = run(x)
            if view == "none":
                ctrls.append(c0[:, None]); scs.append(s0[:, None]); continue
            if view == "hflip":
                c1, s1 = run(x.flip(3)); c1 = c1.clone(); c1[..., 0] = 511 - c1[..., 0]
            else:
                c1, s1 = run(x.flip(2, 3)); c1 = 511 - c1
            ctrls.append(torch.stack([c0, c1], 1)); scs.append(torch.stack([s0, s1], 1))
    for pair in ([0.0] if view == "none" else [float(v) for v in a.pair.split(",")]):
        for solo in ([1.0] if view == "none" else [float(v) for v in a.solo.split(",")]):
            allpts, allsc, allC = [], [], []
            for C_, S_ in zip(ctrls, scs):
                if view == "none":
                    cf, sf = C_[:, 0], S_[:, 0]
                else:
                    p0 = torch.einsum("pm,nkmc->nkpc", B32, C_[:, 0]); p1 = torch.einsum("pm,nkmc->nkpc", B32, C_[:, 1])
                    D = cham(p0, p1)                                        # (N,K,K)
                    d01, j01 = D.min(2); d10, j10 = D.min(1)
                    g1 = torch.gather(C_[:, 1], 1, j01[..., None, None].expand(-1, -1, 10, 2)); s1g = torch.gather(S_[:, 1], 1, j01)
                    g0 = torch.gather(C_[:, 0], 1, j10[..., None, None].expand(-1, -1, 10, 2)); s0g = torch.gather(S_[:, 0], 1, j10)
                    m0 = (d01 <= pair); m1 = (d10 <= pair)
                    f0 = torch.where(m0[..., None, None], 0.5 * (C_[:, 0] + g1), C_[:, 0]); t0 = torch.where(m0, 0.5 * (S_[:, 0] + s1g), solo * S_[:, 0])
                    f1 = torch.where(m1[..., None, None], 0.5 * (C_[:, 1] + g0), C_[:, 1]); t1 = torch.where(m1, 0.5 * (S_[:, 1] + s0g), solo * S_[:, 1])
                    cf = torch.cat([f0, f1], 1); sf = torch.cat([t0, t1], 1)
                p32 = torch.einsum("pm,nkmc->nkpc", B32, cf)
                allC += list(cham(p32, p32).cpu().numpy()); allpts += list(torch.einsum("pm,nkmc->nkpc", B100, cf).cpu().numpy()); allsc += list(sf.cpu().numpy())
            for r in [float(v) for v in a.nms.split(",")]:
                for tau in [float(v) for v in a.taus.split(",")]:
                    preds = {row["uid"]: [q for q in p[nms_keep(s, c, tau, r)]] for row, p, s, c in zip(rows, allpts, allsc, allC)}
                    d = dict(view=view, pair=pair, solo=solo, nms=r, tau=tau, **hc.score(preds, tols=(4, 8))); res.append(d)
                    print(json.dumps(d), flush=True)
            Path(a.out).write_text(json.dumps(res, indent=0))
