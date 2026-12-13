#!/usr/bin/env python3
"""Long arms (>= 80 px) missed at 8 px by a checkpoint at its operating point: what the best candidate curve looks like
(Chamfer, score, rank among candidates near the arm, whether a kept curve of another arm covers it) + a montage."""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw
from scipy.spatial.distance import cdist
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from net import FusedNet, net_kwargs, bspline_basis
from data import B
from deepstarnoodles.dataset import _resample_polyline
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--tau", type=float, default=0.23); ap.add_argument("--nms", type=float, default=5)
a = ap.parse_args(); dev = torch.device("cuda"); torch.set_num_threads(8)
sd = torch.load(a.ckpt, map_location="cpu", weights_only=False); ar = sd["args"]
net = FusedNet(ar["trunk"], pretrained=False, **net_kwargs(ar)); net.load_state_dict(sd["model"]); net.to(dev).eval()
rows = hc.ROWS; imgs = np.stack([np.asarray(Image.open(B / "data" / r["image"]).convert("RGB")) for r in rows])
B100 = torch.from_numpy(bspline_basis(100)).to(dev)
def ch(p, g):
    D = cdist(p, g); return 0.5 * (D.min(1).mean() + D.min(0).mean()), D.min(1).mean(), D.min(0).mean()
recs = []; tiles = []
with torch.no_grad():
    for i in range(0, len(rows), 16):
        x = torch.from_numpy(imgs[i:i + 16]).to(dev).permute(0, 3, 1, 2).float() / 255
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, _, ctrl, sc = net.infer(x)
        P = torch.einsum("pm,nkmc->nkpc", B100, ctrl.float()).cpu().numpy(); S = sc.float().cpu().numpy()
        for k in range(x.shape[0]):
            r = rows[i + k]; gts = [np.asarray(g, float) for g in r["arms_gt"]]
            if not gts: continue
            pts, s = P[k], S[k]
            pr = [_resample_polyline(p.astype(float), spacing=2.0) for p in pts]
            C = np.array([[ch(p, g)[0] for g in gts] for p in pr])
            CC = np.array([[ch(p, q)[0] for q in pr] for p in pr])
            keep = s >= a.tau; order = np.argsort(-np.where(keep, s, -1)); alive = keep.copy()
            for ii, i_ in enumerate(order):
                if alive[i_]:
                    for j in order[ii + 1:]:
                        if alive[j] and CC[i_, j] <= a.nms: alive[j] = False
            kept = np.nonzero(alive)[0]
            pairs = sorted((C[i_, j], i_, j) for i_ in kept for j in range(len(gts)))
            ud, ug = {}, {}
            for c, i_, j in pairs:
                if c > 8: break
                if i_ in ud or j in ug: continue
                ud[i_] = j; ug[j] = i_
            for j, g in enumerate(gts):
                L = np.linalg.norm(np.diff(g, axis=0), axis=1).sum()
                if L < 80 or j in ug: continue
                bi = int(np.argmin(C[:, j])); c, pg, gp = ch(pr[bi], g)
                kept_near = [i_ for i_ in kept if C[i_, j] <= 8]
                reason = ("low_score" if s[bi] < a.tau else ("nms" if not alive[bi] else "taken")) if c <= 8 else ("over" if pg > gp else "trunc")
                other = [(float(C[i_, j]), int(ud[i_]) if i_ in ud else -1) for i_ in kept_near]
                recs.append(dict(uid=r["uid"], j=j, L=float(L), best_c=float(c), best_s=float(s[bi]), reason=reason, kept_near=other,
                                 n_cand8=int((C[:, j] <= 8).sum()), max_s_cand8=float(s[C[:, j] <= 8].max()) if (C[:, j] <= 8).any() else 0.0))
            if len(tiles) < 12 and sum(1 for q in recs if q["uid"] == r["uid"]) >= 3:
                im = Image.fromarray(imgs[i + k]); d = ImageDraw.Draw(im)
                for j, g in enumerate(gts):
                    d.line([tuple(q) for q in g], fill=(0, 255, 0) if j in ug else (255, 255, 0), width=3)
                for i_ in kept:
                    d.line([tuple(q) for q in pts[i_]], fill=(0, 128, 255), width=1)
                for q in recs:
                    if q["uid"] == r["uid"]:
                        bi = int(np.argmin(C[:, q["j"]])); d.line([tuple(z) for z in pts[bi]], fill=(255, 0, 0), width=1)
                        d.text(tuple(pts[bi][50]), f"{q['best_c']:.1f}/{q['best_s']:.2f}", fill=(255, 80, 80))
                tiles.append(im)
from collections import Counter
print("missed long arms", len(recs), Counter(q["reason"] for q in recs))
for rsn in ("low_score", "over", "trunc", "nms", "taken"):
    L = [q for q in recs if q["reason"] == rsn]
    if L:
        print(rsn, "best_c med", round(np.median([q["best_c"] for q in L]), 2), "best_s med", round(np.median([q["best_s"] for q in L]), 3),
              "n_cand8 med", np.median([q["n_cand8"] for q in L]), "max_s_cand8 med", round(np.median([q["max_s_cand8"] for q in L]), 3),
              "L med", round(np.median([q["L"] for q in L])))
Path(a.out + ".json").write_text(json.dumps(recs))
W = Image.new("RGB", (512 * 4, 512 * 3))
for t_, im in enumerate(tiles): W.paste(im, ((t_ % 4) * 512, (t_ // 4) * 512))
W.save(a.out + ".png")
