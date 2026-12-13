#!/usr/bin/env python3
"""Val evaluation of a stage-0 head, end to end from images (Hydra + head, no stage-1 post-processing).

    python evaluate.py --ckpt runs/r1/best.pt --out eval_r1.json
Score threshold (and, separately, the design's built-in Chamfer NMS radius) chosen on val by F1@8.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from fused0 import B, resample, arclen, bspline_basis, sample
from deepstarnoodles.dataset import _resample_polyline
from predictor import Predictor

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--K", type=int, default=48); ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
torch.set_num_threads(12)
rows = hc.ROWS
imgs = [np.asarray(Image.open(B / "data" / r["image"]).convert("RGB")) for r in rows]
gts = [[np.asarray(g, float) for g in r["arms_gt"]] for r in rows]
pr = Predictor("cuda", ckpt=a.ckpt, tau=0.0, K=a.K)
dev = pr.dev
B100 = torch.from_numpy(bspline_basis(100)).to(dev); B32 = torch.from_numpy(bspline_basis(32)).to(dev)

# ---- candidates (all K proposals) and oracle (GT mid anchors)
cand_pts, cand_sc, cand_C = [], [], []
oracle_pts, oracle_stage_ch = [], [[] for _ in range(4)]
with torch.no_grad():
    for i in range(0, len(rows), 16):
        x = torch.from_numpy(np.stack(imgs[i:i + 16])).to(dev).permute(0, 3, 1, 2).float() / 255
        f, act, _ = pr.hydra.feats(x)
        fmap = torch.cat([f.float(), act], 1); hl = pr.head.heat(fmap); ctx = pr.head.ctx(fmap)
        from fused0 import topk_peaks
        anc, hv = topk_peaks(hl, a.K); m = torch.ones(anc.shape[:2], dtype=torch.bool, device=dev)
        st, sc = pr.head.curves(fmap, ctx, anc, hv, m)
        p100 = torch.einsum("pm,nkmc->nkpc", B100, st[-1]); p32 = torch.einsum("pm,nkmc->nkpc", B32, st[-1])
        N, K = sc.shape
        D = torch.cdist(p32.reshape(N, K * 32, 2), p32.reshape(N, K * 32, 2)).reshape(N, K, 32, K, 32)
        mm = D.min(4).values.mean(2); C = 0.5 * (mm + mm.transpose(1, 2))
        cand_pts += list(p100.cpu().numpy()); cand_sc += list(torch.sigmoid(sc).cpu().numpy()); cand_C += list(C.cpu().numpy())
        # oracle anchors: GT arc-0.5 points
        b = gts[i:i + 16]; G_ = max(1, max(len(g) for g in b))
        mid = torch.zeros(N, G_, 2, device=dev); v = torch.zeros(N, G_, dtype=torch.bool, device=dev)
        for k, g in enumerate(b):
            for j, arm in enumerate(g):
                mid[k, j] = torch.from_numpy(resample(arm, 3)[1]).float(); v[k, j] = True
        hvo = sample(hl[:, None], mid[:, :, None])[..., 0, 0]
        sto, _ = pr.head.curves(fmap, ctx, mid, hvo, v)
        for k, g in enumerate(b):
            for s in range(4):
                ps = torch.einsum("pm,kmc->kpc", B100, sto[s][k, :len(g)]).cpu().numpy()
                if s == 3:
                    oracle_pts.append(list(ps))
                for j, arm in enumerate(g):
                    dd = _resample_polyline(ps[j].astype(np.float32), 2.0).astype(float)
                    oracle_stage_ch[s].append(0.5 * (cKDTree(arm).query(dd)[0].mean() + cKDTree(dd).query(arm)[0].mean()))
            if not g:
                oracle_pts.append([])

uids = [r["uid"] for r in rows]
TIPS = {}
for r, g in zip(rows, gts):
    tip = torch.sigmoid(torch.load(hc.SPLITS["val"][1] / f"{r['uid']}.pt")["raw"][9].float()).numpy(); th = []
    for arm in g:
        x, y = int(round(arm[-1, 0])), int(round(arm[-1, 1]))
        th.append(float(tip[max(0, y - 3):y + 4, max(0, x - 3):x + 4].max()))
    TIPS[r["uid"]] = th


def select(tau, nms):
    out = {}
    for u, pts, sc, C in zip(uids, cand_pts, cand_sc, cand_C):
        idx = [int(i) for i in np.argsort(-sc) if sc[i] >= tau]
        if nms > 0:
            kept = []
            for i in idx:
                if all(C[i, j] > nms for j in kept):
                    kept.append(i)
            idx = kept
        out[u] = [pts[i] for i in idx]
    return out


def cham(p, g):
    return 0.5 * (cKDTree(g).query(p)[0].mean() + cKDTree(p).query(g)[0].mean())


def diagnostics(preds):
    """Verifier definitions: dup pairs (pred-pred Chamfer <= 8 px, 2-px resampled) per 100 preds; base offset on 8-px
    matches (+ = starts out along the GT arm); recall on no-tip arms (published Hydra tip heat < 0.1 at GT tip) and
    arms < 40 px."""
    dup = npred = 0; base = []; tipoff = []; notip = [0, 0]; short = [0, 0]
    for r, g in zip(rows, gts):
        dec = [np.asarray(d, float).reshape(-1, 2) for d in preds[r["uid"]]]; dec = [d for d in dec if len(d) >= 2]
        dd = [_resample_polyline(d.astype(np.float32), 2.0).astype(float) for d in dec]
        npred += len(dd)
        for i in range(len(dd)):
            for k in range(i + 1, len(dd)):
                dup += cham(dd[i], dd[k]) <= 8.0
        C = np.array([[cham(p, q) for q in g] for p in dd]).reshape(len(dd), len(g))
        from evalcore import greedy
        m = greedy(C, 8.0) if len(g) else []
        matched = {j for _, j, _ in m}
        for i, j, _ in m:
            P_ = dec[i]; G_ = g[j]
            if np.linalg.norm(P_[0] - G_[-1]) + np.linalg.norm(P_[-1] - G_[0]) < np.linalg.norm(P_[0] - G_[0]) + np.linalg.norm(P_[-1] - G_[-1]):
                P_ = P_[::-1]
            sG = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G_, axis=0), axis=1))]
            tb = G_[min(5, len(G_) - 1)] - G_[0]; tb = tb / (np.linalg.norm(tb) + 1e-9)
            _, kb = cKDTree(G_).query(P_[0])
            base.append(float(sG[kb]) if kb > 0 else float(min(0.0, (P_[0] - G_[0]) @ tb)))
        th = TIPS[r["uid"]]
        for j, arm in enumerate(g):
            if th[j] < 0.1:
                notip[0] += j in matched; notip[1] += 1
            if arclen(arm) < 40:
                short[0] += j in matched; short[1] += 1
    return dict(dup_pairs_per_100=round(100 * dup / max(npred, 1), 2), base_offset_mean_px=round(float(np.mean(base)), 3),
                base_offset_median_px=round(float(np.median(base)), 3), base_gt5_out=round(float(np.mean(np.array(base) > 5)), 4),
                notip_recall=round(notip[0] / max(notip[1], 1), 4), notip_n=notip[1], short40_recall=round(short[0] / max(short[1], 1), 4), short40_n=short[1],
                n_pred=npred)


res = {"ckpt": a.ckpt}
TOLS = (2, 3, 4, 5, 6, 8)
taus = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5] if not a.quick else [0.15, 0.25, 0.35]
sweep = {}
for nms in (0.0, 7.0):
    for tau in taus:
        sweep[f"tau{tau}_nms{nms}"] = s = hc.score(select(tau, nms), (4, 8)); s.update(tau=tau, nms=nms)
        print("sweep", tau, nms, s, flush=True)
res["sweep"] = sweep
for nms in (0.0, 7.0):
    best = max((v for v in sweep.values() if v["nms"] == nms), key=lambda v: v["f1_8"])
    p = select(best["tau"], nms)
    full = hc.score(p, TOLS); full.update(tau=best["tau"], nms=nms)
    full.update(diagnostics(p))
    res[f"chosen_nms{nms}"] = full; print("chosen", json.dumps(full), flush=True)
# oracle anchors
op = {u: pts for u, pts in zip(uids, oracle_pts)}
o = hc.score(op, TOLS); o.update(diagnostics(op))
o["stage_chamfer_median"] = [round(float(np.median(c)), 3) for c in oracle_stage_ch]
o["stage_frac_le8"] = [round(float(np.mean(np.array(c) <= 8)), 4) for c in oracle_stage_ch]
o["stage_frac_le4"] = [round(float(np.mean(np.array(c) <= 4)), 4) for c in oracle_stage_ch]
res["oracle_gt_anchors"] = o; print("oracle", json.dumps(o), flush=True)
if not a.quick:
    pub = json.load(open(B / "anchor" / "ours_val.json"))
    pp = hc.score(pub, TOLS); pp.update(diagnostics(pub)); res["published_decode_same_code"] = pp; print("published", json.dumps(pp), flush=True)
Path(a.out).write_text(json.dumps(res, indent=1))
