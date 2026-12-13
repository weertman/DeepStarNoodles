"""Diagnostic: is the score overfit? E13 no-NMS monitor F1 + score of good curves, train subset vs val."""
import sys, json, numpy as np, torch
sys.path.insert(0, "$CAMPAIGN/ours_hc/fused/distill/code")
from net import FusedNet, net_kwargs, bspline_basis, chamfer_matrix
from data import load_split
from evalcore import monitor
dev = torch.device("cuda"); torch.set_num_threads(8)
sd = torch.load(sys.argv[1], map_location="cpu", weights_only=False); ar = sd["args"]
net = FusedNet(ar["trunk"], pretrained=False, **net_kwargs(ar)); net.load_state_dict(sd["model"]); net.to(dev).eval()
B100 = torch.from_numpy(bspline_basis(100)).to(dev)
for split, n in (("train", 1000), ("val", 10000)):
    D = load_split(split); rows = D["rows"][:n]; imgs = D["imgs"][:n]
    gts = [[np.asarray(g, np.float32) for g in r["arms_gt"]] for r in rows]
    cands = []; good = []; bad = []
    with torch.no_grad():
        for i in range(0, len(rows), 16):
            x = torch.from_numpy(imgs[i:i + 16]).to(dev).permute(0, 3, 1, 2).float() / 255
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, _, ctrl, sc = net.infer(x)
            pts = torch.einsum("pm,nkmc->nkpc", B100, ctrl)
            for k in range(x.shape[0]):
                cands.append((pts[k].cpu().numpy(), sc[k].cpu().numpy()))
                g = gts[i + k]
                if len(g):
                    C = torch.stack([0.5 * (torch.cdist(pts[k].reshape(-1, 2), torch.from_numpy(gg).to(dev)).reshape(pts.shape[1], 100, -1).min(2).values.mean(1)
                                     + torch.cdist(pts[k].reshape(-1, 2), torch.from_numpy(gg).to(dev)).reshape(pts.shape[1], 100, -1).min(1).values.mean(1)) for gg in g], 1)
                    # per GT arm: best score among curves within 6 px
                    s = sc[k][:, None].expand_as(C)
                    bs = torch.where(C <= 6, s, torch.zeros_like(s)).max(0).values
                    good += bs[(C <= 6).any(0)].cpu().tolist()
    res = monitor(cands, gts, taus=(0.19, 0.21, 0.23, 0.25, 0.27, 0.3))
    b8 = max((v for k, v in res.items() if k[1] == 8), key=lambda v: v[2]); b4 = max((v for k, v in res.items() if k[1] == 4), key=lambda v: v[2])
    g = np.array(good)
    print(split, len(rows), "noNMS best@8", b8, "best@4", b4, "| GT arms with a <=6px curve: best score median %.3f, frac<0.25 %.3f" % (np.median(g), (g < 0.25).mean()), flush=True)
