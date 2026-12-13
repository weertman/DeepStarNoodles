#!/usr/bin/env python3
"""Inference-variant sweep on val for one checkpoint (no retraining): extra refiner passes (the last refiner reused),
number of anchor / tip proposals. tau x built-in NMS swept with the paper matcher (hc.score at 4 and 8 px).

    python evalvar.py --ckpt ../best/r2d_ft_ctrl_ep008.pt --extra 0,1 --K 48,64 --out ../runs/x.json
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from net import FusedNet, net_kwargs, bspline_basis
from data import B

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--extra", default="0"); ap.add_argument("--K", default="48"); ap.add_argument("--ktip", default="16")
ap.add_argument("--smode", default="o2o"); ap.add_argument("--taus", default="0.19,0.21,0.23,0.25,0.27,0.29,0.31"); ap.add_argument("--nms", default="0,5,7")
a = ap.parse_args()
torch.set_num_threads(8); dev = torch.device("cuda")
sd = torch.load(a.ckpt, map_location="cpu", weights_only=False); ar = sd["args"]
net = FusedNet(ar["trunk"], pretrained=False, **net_kwargs(ar)); net.load_state_dict(sd["model"]); net.to(dev).eval()
rows = hc.ROWS
imgs = np.stack([np.asarray(Image.open(B / "data" / r["image"]).convert("RGB")) for r in rows])
B100 = torch.from_numpy(bspline_basis(100)).to(dev); B32 = torch.from_numpy(bspline_basis(32)).to(dev)


def arm_fwd(arm, maps, ctxmap, anchor, heatv, ptype, mask, extra):
    N, K, _ = anchor.shape; hv = heatv / 4
    from net import sample, NCTRL
    w = sample(ctxmap, anchor[:, :, None] + arm.woff[None, None]).flatten(2)
    ctrl = anchor[:, :, None] + arm.init(torch.cat([w, hv[..., None], ptype[..., None]], -1)).reshape(N, K, NCTRL, 2) * 16
    for r in list(arm.refine) + [arm.refine[-1]] * extra:
        ctrl, tok = r(maps, ctrl, anchor, hv, ptype, mask, arm.Bp, arm.pBp)
    if arm.sref is not None:
        _, tok = arm.sref([maps[1]] if getattr(arm, "score_act", False) else maps, ctrl, anchor, hv, ptype, mask, arm.Bp, arm.pBp)
    sin = torch.cat([tok, hv[..., None], ptype[..., None]], -1)
    return ctrl, arm.score_of(sin, maps, ctrl, mask), (arm.score2(sin)[..., 0] if arm.score2 is not None else None)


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


res = []
for smode, extra in [(m_, int(x)) for m_ in a.smode.split(",") for x in a.extra.split(",")]:
    for K in [int(x) for x in a.K.split(",")]:
        for kt in [int(x) for x in a.ktip.split(",")]:
            net.K, net.Ktip = K, kt
            P, S_, Cc = [], [], []
            t0 = time.time()
            with torch.no_grad():
                for i in range(0, len(rows), 16):
                    x = torch.from_numpy(imgs[i:i + 16]).to(dev).permute(0, 3, 1, 2).float() / 255
                    N = x.shape[0]
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        p4, p8, raw18, al = net.dense(x)
                        maps, ctx, _ = net.arm_inputs(p4, p8, raw18, al)
                        anc, hv, pt = net.proposals(al, raw18)
                        ctrl, sc, s2 = arm_fwd(net.arm, maps, ctx, anc, hv, pt, torch.ones(anc.shape[:2], dtype=torch.bool, device=dev), extra)
                    ctrl = ctrl.float(); sc = torch.sigmoid(sc.float())
                    if smode != "o2o":
                        p2 = torch.sigmoid(s2.float()); sc = p2 if smode == "o2m" else torch.sqrt(sc * p2)
                    p32 = torch.einsum("pm,nkmc->nkpc", B32, ctrl); Kk = sc.shape[1]
                    D = torch.cdist(p32.reshape(N, Kk * 32, 2), p32.reshape(N, Kk * 32, 2)).reshape(N, Kk, 32, Kk, 32)
                    mm = D.min(4).values.mean(2)
                    P += list(torch.einsum("pm,nkmc->nkpc", B100, ctrl).cpu().numpy()); S_ += list(sc.cpu().numpy()); Cc += list((0.5 * (mm + mm.transpose(1, 2))).cpu().numpy())
            for r in [float(x) for x in a.nms.split(",")]:
                for tau in [float(x) for x in a.taus.split(",")]:
                    preds = {}
                    for row, p, s, c in zip(rows, P, S_, Cc):
                        k = nms_keep(s, c, tau, r); preds[row["uid"]] = [q for q in p[k]]
                    sc_ = hc.score(preds, tols=(4, 8))
                    d = dict(smode=smode, extra=extra, K=K, ktip=kt, nms=r, tau=tau, **sc_); res.append(d)
                    print(json.dumps(d), flush=True)
            Path(a.out).write_text(json.dumps(res, indent=0))
