#!/usr/bin/env python3
"""Val error anatomy of a stage-1 checkpoint: why GT arms are missed at 8 px and why 8-px matches fail at 4 px.

    python missed.py --ckpt ../runs/y3_yolo_match/ep012.pt --tau 0.25 --nms 0 --ktip 0 --out ../runs/y3_yolo_match/missed.json

Missed GT arm (no kept prediction within 8 px, greedy match as the scorer) -> one category:
  no_anchor     no proposal anchor within 10 px of the GT polyline
  bad_curve     anchor(s) on the arm but no proposal's final curve within 8 px (split: truncated = GT->pred side dominates,
                overshoot = pred->GT side dominates)
  low_score     a curve within 8 px exists but all such curves score < tau
  suppressed    a curve within 8 px with score >= tau exists but was removed by NMS or taken by another GT arm
8->4 failures (matched at 8, not at 4): base-end error, tip-end error, one-sided Chamfers.
False positives at the operating point: duplicate (<= 8 px from a kept TP), near (8-16 px from a GT arm), junk.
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
from data import arclen, B
from evalcore import greedy
from deepstarnoodles.dataset import _resample_polyline

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--tau", type=float, default=0.25); ap.add_argument("--nms", type=float, default=0.0); ap.add_argument("--ktip", type=int, default=0)
a = ap.parse_args()
torch.set_num_threads(8); dev = torch.device("cuda")
sd = torch.load(a.ckpt, map_location="cpu", weights_only=False); ar = sd["args"]
net = FusedNet(ar["trunk"], pretrained=False, **net_kwargs(ar))
net.load_state_dict(sd["model"]); net.to(dev).eval(); net.Ktip = a.ktip
rows = hc.ROWS
gts = [[np.asarray(g, float) for g in r["arms_gt"]] for r in rows]
B100 = torch.from_numpy(bspline_basis(100)).to(dev)
TIPS = {}
for r, g in zip(rows, gts):
    tip = torch.sigmoid(torch.load(hc.SPLITS["val"][1] / f"{r['uid']}.pt")["raw"][9].float()).numpy()
    TIPS[r["uid"]] = [float(tip[max(0, int(round(q[-1, 1])) - 3):int(round(q[-1, 1])) + 4, max(0, int(round(q[-1, 0])) - 3):int(round(q[-1, 0])) + 4].max()) for q in g]


def ch2(p, g):
    a_ = cKDTree(g).query(p)[0].mean(); b_ = cKDTree(p).query(g)[0].mean()
    return 0.5 * (a_ + b_), a_, b_


cats = {k: 0 for k in ("no_anchor", "bad_curve_trunc", "bad_curve_over", "low_score", "suppressed")}
cat_by = {"notip": dict(cats), "short40": dict(cats), "long": dict(cats)}
n_gt = {"all": 0, "notip": 0, "short40": 0, "long": 0}
e84 = []; e4 = []; fp = dict(duplicate=0, near=0, junk=0); n_tp = 0; lowscore_best = []
with torch.no_grad():
    for i0 in range(0, len(rows), 16):
        x = torch.from_numpy(np.stack([np.asarray(Image.open(B / "data" / r["image"]).convert("RGB")) for r in rows[i0:i0 + 16]])).to(dev).permute(0, 3, 1, 2).float() / 255
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p4, p8, raw18, al = net.dense(x)
            maps, ctx, _ = net.arm_inputs(p4, p8, raw18, al)
            anc, hv, pt = net.proposals(al, raw18)
            st, sc = net.arm(maps, ctx, anc, hv, pt, torch.ones(anc.shape[:2], dtype=torch.bool, device=dev))
        P100 = torch.einsum("pm,nkmc->nkpc", B100, st[-1].float()).cpu().numpy(); SC = torch.sigmoid(sc.float()).cpu().numpy(); AN = anc.float().cpu().numpy()
        for k in range(x.shape[0]):
            r = rows[i0 + k]; g = gts[i0 + k]; th = TIPS[r["uid"]]
            dd = [_resample_polyline(q.astype(np.float32), 2.0).astype(float) for q in P100[k]]
            order = [int(j) for j in np.argsort(-SC[k]) if SC[k][j] >= a.tau]
            if a.nms > 0:
                kept = []
                for j in order:
                    if all(ch2(dd[j], dd[q])[0] > a.nms for q in kept):
                        kept.append(j)
                order = kept
            Call = np.array([[ch2(q, arm)[0] for arm in g] for q in dd]).reshape(len(dd), len(g))
            Ck = Call[order]
            m8 = greedy(Ck, 8.0) if len(g) else []
            m4 = greedy(Ck, 4.0) if len(g) else []
            got8 = {j for _, j, _ in m8}; got4 = {j for _, j, _ in m4}; tp_pred = {order[i] for i, _, _ in m8}
            n_tp += len(m8)
            for i, j, c in m8:
                q = P100[k][order[i]]; G_ = g[j]
                if np.linalg.norm(q[0] - G_[0]) + np.linalg.norm(q[-1] - G_[-1]) > np.linalg.norm(q[0] - G_[-1]) + np.linalg.norm(q[-1] - G_[0]):
                    q = q[::-1]
                _, pg, gp = ch2(dd[order[i]], G_)
                rec = dict(c=c, base=float(np.linalg.norm(q[0] - G_[0])), tip=float(np.linalg.norm(q[-1] - G_[-1])), pg=pg, gp=gp, L=arclen(G_), notip=th[j] < 0.1)
                (e4 if j in got4 else e84).append(rec)
            for i in range(len(order)):
                if order[i] in tp_pred:
                    continue
                q = order[i]
                if any(ch2(dd[q], dd[t])[0] <= 8 for t in tp_pred):
                    fp["duplicate"] += 1
                elif len(g) and Call[q].min() <= 16:
                    fp["near"] += 1
                else:
                    fp["junk"] += 1
            for j, arm in enumerate(g):
                grp = "notip" if th[j] < 0.1 else ("short40" if arclen(arm) < 40 else "long")
                n_gt["all"] += 1; n_gt[grp] += 1
                if j in got8:
                    continue
                dan = cKDTree(arm).query(AN[k])[0]
                good = Call[:, j] <= 8
                if not (dan <= 10).any():
                    c = "no_anchor"
                elif not good.any():
                    jb = int(np.argmin(np.where(dan <= 10, Call[:, j], 1e9)))
                    _, pg, gp = ch2(dd[jb], arm)
                    c = "bad_curve_trunc" if gp >= pg else "bad_curve_over"
                elif not (good & (SC[k] >= a.tau)).any():
                    c = "low_score"; lowscore_best.append(float(SC[k][good].max()))
                else:
                    c = "suppressed"
                cats[c] += 1; cat_by[grp][c] += 1


def summ(L):
    if not L:
        return {}
    A = {k: np.array([d[k] for d in L], float) for k in ("c", "base", "tip", "pg", "gp", "L")}
    return dict(n=len(L), chamfer_med=round(float(np.median(A["c"])), 2), base_err_med=round(float(np.median(A["base"])), 2),
                tip_err_med=round(float(np.median(A["tip"])), 2), base_gt8=round(float(np.mean(A["base"] > 8)), 3), tip_gt8=round(float(np.mean(A["tip"] > 8)), 3),
                pred_to_gt_med=round(float(np.median(A["pg"])), 2), gt_to_pred_med=round(float(np.median(A["gp"])), 2), len_med=round(float(np.median(A["L"])), 1),
                notip_frac=round(float(np.mean([d["notip"] for d in L])), 3))


nm = n_gt["all"] - n_tp
res = dict(ckpt=a.ckpt, tau=a.tau, nms=a.nms, ktip=a.ktip, n_gt=n_gt, tp8=n_tp, missed8=nm,
           missed_categories={k: [v, round(v / max(nm, 1), 3)] for k, v in cats.items()}, missed_by_group=cat_by,
           low_score_best_score_quartiles=[round(float(q), 3) for q in np.percentile(lowscore_best, [25, 50, 75])] if lowscore_best else None,
           fp=fp, matched4=summ(e4), matched8_not4=summ(e84))
print(json.dumps(res, indent=1))
Path(a.out).write_text(json.dumps(res, indent=1))
