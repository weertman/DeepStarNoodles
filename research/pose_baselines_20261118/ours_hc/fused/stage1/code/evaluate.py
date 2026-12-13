#!/usr/bin/env python3
"""Full val evaluation of a stage-1 fused network, end to end from images (no stage-1 post-processing).

    python evaluate.py --ckpt ../runs/t1_dino/ep024.pt --out ../runs/t1_dino/eval_ep024.json [--quick]

- all K proposals scored; score threshold tau swept on val with no NMS (headline) and with the built-in 7-px Chamfer
  NMS; tau chosen for F1@8 and, separately, F1@4 (both reported);
- the paper matcher (hc.score) at 2-8 px; diagnostics as in stage 0 (verifier definitions);
- oracle GT mid-point anchors (refiner ceiling);
- dense quality vs the published Hydra on val (support Dice, landmark/base/tip peak recall within 6 px, embedding
  centroid accuracy).
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from net import FusedNet, net_kwargs, bspline_basis, sample
from data import resample, arclen, B, CACHE
from evalcore import greedy
from deepstarnoodles.dataset import _resample_polyline
from deepstarnoodles.embedding_loss import embedding_centroid_accuracy

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--quick", action="store_true"); ap.add_argument("--ktip", type=int, default=-1, help="override tip proposals at inference"); ap.add_argument("--no_dense", action="store_true")
ap.add_argument("--taus", default="", help="comma list overriding the tau sweep"); ap.add_argument("--nms_list", default="", help="comma list overriding NMS radii")
a = ap.parse_args()
torch.set_num_threads(8)
dev = torch.device("cuda")


def load_net(ckpt):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False); ar = sd["args"]
    net = FusedNet(ar["trunk"], pretrained=False, **net_kwargs(ar))
    net.load_state_dict(sd["model"]); return net.to(dev).eval(), ar


net, ar = load_net(a.ckpt)
if a.ktip >= 0:
    net.Ktip = a.ktip
rows = hc.ROWS
imgs = np.stack([np.asarray(Image.open(B / "data" / r["image"]).convert("RGB")) for r in rows])
gts = [[np.asarray(g, float) for g in r["arms_gt"]] for r in rows]
B100 = torch.from_numpy(bspline_basis(100)).to(dev); B32 = torch.from_numpy(bspline_basis(32)).to(dev)
dense_u8 = np.load(CACHE / "val_dense_u8.npy", mmap_mode="r") if not a.no_dense else None
inst_i8 = np.load(CACHE / "val_inst_i8.npy", mmap_mode="r") if not a.no_dense else None

cand_pts, cand_sc, cand_C, oracle_pts, cand_pt = [], [], [], [], []
dq = {"ours": dict(inter=0, ps=0, ts=0, emb=[], peaks={}), "hydra": dict(inter=0, ps=0, ts=0, emb=[], peaks={})}
PEAK_CH = {"mouth": 5, "madreporite": 6, "butthole": 7, "base": 8, "tip": 9}


def peak_stats(store, prob, tgt_u8):
    """GT peaks = local maxima of the target heatmap (>= 0.5); hit = predicted prob >= 0.3 within 6 px; + distance."""
    for name, ch in PEAK_CH.items():
        t = torch.from_numpy(tgt_u8[ch].astype(np.float32) / 255)
        mx = F.max_pool2d(t[None, None], 5, 1, 2)[0, 0]
        ys, xs = torch.nonzero((t >= 0.5) & (t == mx), as_tuple=True)
        pr = prob[ch]
        st = store.setdefault(name, [0, 0, []])
        for y, x in zip(ys.tolist(), xs.tolist()):
            y0, y1, x0, x1 = max(0, y - 6), min(512, y + 7), max(0, x - 6), min(512, x + 7)
            w = pr[y0:y1, x0:x1]
            st[1] += 1
            if float(w.max()) >= 0.3:
                st[0] += 1
                k = int(torch.argmax(w)); yy, xx = divmod(k, w.shape[1])
                st[2].append(float(np.hypot(yy + y0 - y, xx + x0 - x)))


def dense_update(store, raw10, emb, i0):
    prob = torch.cat([torch.sigmoid(raw10[:, 0:2]), torch.tanh(raw10[:, 2:4]), torch.sigmoid(raw10[:, 4:10])], 1).cpu()
    for k in range(raw10.shape[0]):
        t = dense_u8[i0 + k]
        sup_t = torch.from_numpy(t[0] > 127); sup_p = prob[k, 0] >= 0.5
        store["inter"] += int((sup_t & sup_p).sum()); store["ps"] += int(sup_p.sum()); store["ts"] += int(sup_t.sum())
        peak_stats(store["peaks"], prob[k], t)
        ins = torch.from_numpy(inst_i8[i0 + k].astype(np.int64))[None]
        if int((ins > 0).sum()):
            store["emb"].append(embedding_centroid_accuracy(emb[k:k + 1].float().cpu(), ins))


t0 = time.time()
with torch.no_grad():
    for i in range(0, len(rows), 16):
        x = torch.from_numpy(imgs[i:i + 16]).to(dev).permute(0, 3, 1, 2).float() / 255
        N = x.shape[0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p4, p8, raw18, al = net.dense(x)
            maps, ctx, _ = net.arm_inputs(p4, p8, raw18, al)
            anc, hv, pt = net.proposals(al, raw18)
            st, sc = net.arm(maps, ctx, anc, hv, pt, torch.ones(anc.shape[:2], dtype=torch.bool, device=dev))
        ctrl = st[-1].float(); sc = torch.sigmoid(sc.float())
        p100 = torch.einsum("pm,nkmc->nkpc", B100, ctrl); p32 = torch.einsum("pm,nkmc->nkpc", B32, ctrl)
        K = sc.shape[1]
        D = torch.cdist(p32.reshape(N, K * 32, 2), p32.reshape(N, K * 32, 2)).reshape(N, K, 32, K, 32)
        mm = D.min(4).values.mean(2); C = 0.5 * (mm + mm.transpose(1, 2))
        cand_pts += list(p100.cpu().numpy()); cand_sc += list(sc.cpu().numpy()); cand_C += list(C.cpu().numpy()); cand_pt += list(pt.cpu().numpy())
        # oracle anchors at the GT arc mid point
        b = gts[i:i + 16]; G_ = max(1, max(len(g) for g in b))
        mid = torch.zeros(N, G_, 2, device=dev); v = torch.zeros(N, G_, dtype=torch.bool, device=dev)
        for k, g in enumerate(b):
            for j, arm in enumerate(g):
                mid[k, j] = torch.from_numpy(resample(arm, 3)[1]).float(); v[k, j] = True
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hvo = sample(al.float()[:, None], mid[:, :, None])[..., 0, 0]
            sto, _ = net.arm(maps, ctx, mid, hvo, torch.zeros_like(hvo), v)
        for k, g in enumerate(b):
            oracle_pts.append(list(torch.einsum("pm,kmc->kpc", B100, sto[-1][k, :len(g)].float()).cpu().numpy()) if g else [])
        if not a.no_dense:
            up = F.interpolate(raw18.float(), size=(512, 512), mode="bilinear", align_corners=False)
            dense_update(dq["ours"], up[:, :10], up[:, 10:18], i)
            hraw = torch.stack([torch.load(hc.SPLITS["val"][1] / f"{rows[i + k]['uid']}.pt")["raw"].float() for k in range(N)])
            dense_update(dq["hydra"], hraw[:, :10], hraw[:, 10:18], i)
print("forward done", round(time.time() - t0, 1), "s", flush=True)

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
    matches (+ = starts out along the GT arm); recall on no-tip arms (published Hydra tip heat < 0.1 at the GT tip)
    and arms < 40 px."""
    dup = npred = 0; base = []; notip = [0, 0]; short = [0, 0]
    for r, g in zip(rows, gts):
        dec = [np.asarray(d, float).reshape(-1, 2) for d in preds[r["uid"]]]; dec = [d for d in dec if len(d) >= 2]
        dd = [_resample_polyline(d.astype(np.float32), 2.0).astype(float) for d in dec]
        npred += len(dd)
        for i in range(len(dd)):
            for k in range(i + 1, len(dd)):
                dup += cham(dd[i], dd[k]) <= 8.0
        C = np.array([[cham(p, q) for q in g] for p in dd]).reshape(len(dd), len(g))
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
    return dict(dup_pairs_per_100=round(100 * dup / max(npred, 1), 2), base_offset_mean_px=round(float(np.mean(base)), 3) if base else None,
                base_offset_median_px=round(float(np.median(base)), 3) if base else None,
                base_gt5_out=round(float(np.mean(np.array(base) > 5)), 4) if base else None,
                notip_recall=round(notip[0] / max(notip[1], 1), 4), notip_n=notip[1], short40_recall=round(short[0] / max(short[1], 1), 4),
                short40_n=short[1], n_pred=npred)


res = {"ckpt": a.ckpt, "args": ar, "ktip_infer": net.Ktip}
TOLS = (2, 3, 4, 5, 6, 8)
taus = [0.03, 0.05, 0.07, 0.1, 0.12, 0.15, 0.18, 0.21, 0.25, 0.3, 0.35, 0.4, 0.5] if not a.quick else [0.05, 0.1, 0.15, 0.2]
sweep = {}
NMS_LIST = tuple(float(v) for v in a.nms_list.split(",")) if a.nms_list else (0.0, 5.0, 7.0, 10.0)
if a.taus:
    taus = [float(v) for v in a.taus.split(",")]
for nms in NMS_LIST:
    for tau in (taus if (nms in (0.0, 7.0) or a.taus) else [t for t in taus if 0.12 <= t <= 0.4]):
        s = hc.score(select(tau, nms), (4, 8)); s.update(tau=tau, nms=nms); sweep[f"tau{tau}_nms{nms}"] = s
        print("sweep", tau, nms, {k: round(v, 4) for k, v in s.items() if isinstance(v, float)}, flush=True)
res["sweep"] = sweep
for nms in NMS_LIST:
    for crit in ("f1_8", "f1_4"):
        best = max((v for v in sweep.values() if v["nms"] == nms), key=lambda v: v[crit])
        p = select(best["tau"], nms)
        full = hc.score(p, TOLS); full.update(tau=best["tau"], nms=nms, selected_by=crit)
        full.update(diagnostics(p))
        res[f"chosen_nms{nms}_by_{crit}"] = full; print("chosen", nms, crit, json.dumps(full), flush=True)


def loss_breakdown(tau):
    """Per GT arm: does any proposal's final curve lie within 8 px (Chamfer, 2-px resampled), and does such a curve
    have score >= tau? Split by no-tip / short arms; plus which proposal type (anchor / tip) gave the best curve."""
    recs = []
    for r, g, pts, sc, ptype in zip(rows, gts, cand_pts, cand_sc, cand_pt):
        dd = [_resample_polyline(q.astype(np.float32), 2.0).astype(float) for q in pts]
        th = TIPS[r["uid"]]
        for j, arm in enumerate(g):
            C = np.array([cham(q, arm) for q in dd]); good = C <= 8
            recs.append(dict(notip=th[j] < 0.1, short=arclen(arm) < 40, any8=bool(good.any()), any8s=bool((good & (sc >= tau)).any()),
                             tip_only=bool(good.any() and not (good & (ptype == 0)).any())))
    out = {}
    for name, sel in [("all", lambda q: True), ("notip", lambda q: q["notip"]), ("short40", lambda q: q["short"])]:
        ss = [q for q in recs if sel(q)]
        out[name] = dict(n=len(ss), some_curve_within8=round(float(np.mean([q["any8"] for q in ss])), 4),
                         and_score_ge_tau=round(float(np.mean([q["any8s"] for q in ss])), 4),
                         only_tip_proposals_give_it=round(float(np.mean([q["tip_only"] for q in ss])), 4))
    return out


res["loss_breakdown"] = loss_breakdown(res["chosen_nms0.0_by_f1_8"]["tau"]); print("breakdown", json.dumps(res["loss_breakdown"]), flush=True)
op = {u: pts for u, pts in zip(uids, oracle_pts)}
o = hc.score(op, TOLS); o.update(diagnostics(op)); res["oracle_gt_anchors"] = o
print("oracle", json.dumps(o), flush=True)
if not a.no_dense:
    for k, st in dq.items():
        res[f"dense_{k}"] = dict(support_dice=round(2 * st["inter"] / max(st["ps"] + st["ts"], 1), 4),
                                 emb_centroid_acc=round(float(np.mean(st["emb"])), 4),
                                 **{f"{n}_recall6": round(v[0] / max(v[1], 1), 4) for n, v in st["peaks"].items()},
                                 **{f"{n}_err_med": round(float(np.median(v[2])), 2) if v[2] else None for n, v in st["peaks"].items()},
                                 **{f"{n}_n": v[1] for n, v in st["peaks"].items()})
        print("dense", k, json.dumps(res[f"dense_{k}"]), flush=True)
Path(a.out).write_text(json.dumps(res, indent=1))
