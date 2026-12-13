#!/usr/bin/env python3
"""Train the stage-0 arm head on the frozen published Hydra (train split only; val for monitoring/selection).

    CUDA_VISIBLE_DEVICES=0 taskset -c 52-63 python train.py --out runs/r1 --epochs 40
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fused0 import FrozenHydra, ArmHead, topk_peaks, sample, chamfer_matrix, G, S
from data0 import load_split, Augmenter, build_targets, heat_target
from evalcore import head_forward, monitor

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--batch", type=int, default=16); ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--K", type=int, default=48); ap.add_argument("--jitter", type=float, default=2.0)
ap.add_argument("--assign", type=float, default=6.0, help="set-B geometry assignment radius to GT mid (px)")
ap.add_argument("--qtau", type=float, default=4.0, help="score target exp(-chamfer/qtau)")
ap.add_argument("--base_w", type=float, default=2.0); ap.add_argument("--val_every", type=int, default=5)
ap.add_argument("--max_train", type=int, default=0); ap.add_argument("--seed", type=int, default=20261120)
a = ap.parse_args()
torch.set_num_threads(12)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
log = open(out / "train.log", "a")
def P(*s):
    msg = " ".join(str(x) for x in s); print(msg, flush=True); log.write(msg + "\n"); log.flush()
P("args", json.dumps(vars(a)))
dev = torch.device("cuda")
rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
t0 = time.time()
rows, imgs, arms, ign = load_split("train")
if a.max_train:
    rows, imgs, arms = rows[:a.max_train], imgs[:a.max_train], arms[:a.max_train]; ign = {k: v for k, v in ign.items() if k < a.max_train}
vrows, vimgs, varms, _ = load_split("val")
vgts = [[np.asarray(g, np.float32) for g in r["arms_gt"]] for r in vrows]
P(f"loaded train {len(rows)} val {len(vrows)} in {time.time() - t0:.0f}s")
hydra = FrozenHydra("cuda")
head = ArmHead().to(dev)
P("head params", sum(p.numel() for p in head.parameters()))
aug = Augmenter(dev)
opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.01)
spe = len(rows) // a.batch; total = spe * a.epochs; warm = 300
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * min(s, total) / total))))
SW = (0.25, 0.5, 0.75, 1.0)


def focal_heat(logit, tgt, valid):
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = (tgt >= 0.999).float() * valid
    neg = (1 - pos) * valid
    lp = -((1 - p) ** 2) * torch.log(p) * pos
    ln = -((1 - tgt) ** 4) * (p ** 2) * torch.log(1 - p) * neg
    return (lp.sum() + ln.sum()) / pos.sum().clamp(min=1)


def geo_loss(stages, b64, gt, valid):
    """gt (N,K,64,2), valid (N,K) -> weighted loss, and per-stage mean chamfer for logging."""
    tot, chs = 0.0, []
    n = valid.float().sum().clamp(min=1)
    for w, c in zip(SW, stages):
        pts = torch.einsum("pm,nkmc->nkpc", b64, c)
        D = torch.cdist(pts.flatten(0, 1), gt.flatten(0, 1))            # (NK,64,64)
        ch = 0.5 * (D.min(2).values.mean(1) + D.min(1).values.mean(1)).reshape(valid.shape)
        base = (pts[:, :, 0] - gt[:, :, 0]).norm(dim=-1); tip = (pts[:, :, -1] - gt[:, :, -1]).norm(dim=-1)
        ordl = (pts - gt).norm(dim=-1).mean(-1)
        l = (ch + a.base_w * base + tip + 0.25 * ordl) / 8
        tot = tot + w * (l * valid).sum() / n
        chs.append(float((ch * valid).sum() / n))
    return tot, chs


def pad_gt(tg, K):
    N = len(tg); gt = torch.zeros(N, max(K, 1), 64, 2); mid = torch.zeros(N, max(K, 1), 2); v = torch.zeros(N, max(K, 1), dtype=torch.bool)
    for i, (g, m) in enumerate(tg):
        k = len(g)
        if k:
            gt[i, :k] = torch.from_numpy(g); mid[i, :k] = torch.from_numpy(m); v[i, :k] = True
    return gt.to(dev), mid.to(dev), v.to(dev)


@torch.no_grad()
def validate(ep):
    head.eval(); cands = []; oracle = [[] for _ in range(4)]
    for i in range(0, len(vrows), 16):
        x = torch.from_numpy(vimgs[i:i + 16]).to(dev).permute(0, 3, 1, 2).float() / 255
        f, act, _ = hydra.feats(x)
        o = head_forward(head, f, act, a.K)
        for k in range(x.shape[0]):
            cands.append((o["pts"][-1][k].cpu().numpy(), o["score"][k].cpu().numpy()))
        tg = build_targets(varms[i:i + 16]); gt, mid, v = pad_gt(tg, max(len(t[0]) for t in tg))
        oo = head_forward(head, f, act, anchors=mid, mask=v)
        for s in range(4):
            g = torch.nn.functional.interpolate(gt.flatten(0, 1).transpose(1, 2), 100, mode="linear", align_corners=True).transpose(1, 2).reshape(*gt.shape[:2], 100, 2)
            D = torch.cdist(oo["pts"][s].flatten(0, 1), g.flatten(0, 1))
            ch = 0.5 * (D.min(2).values.mean(1) + D.min(1).values.mean(1)).reshape(v.shape)
            oracle[s] += ch[v].cpu().tolist()
    res = monitor(cands, vgts)
    best = max(res.items(), key=lambda kv: kv[1][2] if kv[0][1] == 8 else -1)
    P(f"VAL ep {ep} best tau {best[0][0]} @8 P/R/F1 {best[1]} | @4 at same tau {res[(best[0][0], 4)]} | oracle chamfer median per stage",
      [round(float(np.median(o)), 2) for o in oracle], "frac<=8", round(float(np.mean(np.array(oracle[-1]) <= 8)), 4))
    P("VAL taus @8", {k[0]: v for k, v in res.items() if k[1] == 8})
    head.train()
    return best[1][2]


step = 0; best_f1 = -1; tl = time.time(); agg = {}
head.train()
for ep in range(1, a.epochs + 1):
    perm = rng.permutation(len(rows))
    for bi in range(spe):
        idx = perm[bi * a.batch:(bi + 1) * a.batch]; N = len(idx)
        A, t = aug.params(N, rng)
        x = torch.from_numpy(imgs[idx]).to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
        x = aug.warp(x, A, t); x = aug.photometric(x, rng)
        igm = torch.zeros(N, 1, S, S, device=dev)
        for k, j in enumerate(idx):
            if j in ign:
                igm[k, 0] = torch.from_numpy(ign[j].copy()).to(dev).float()
        if igm.any():
            igm = aug.warp(igm, A, t, mode="nearest")
        ig128 = F.max_pool2d(igm, 4)[:, 0] > 0
        c = (S - 1) / 2
        tarms = [[(p - c) @ A[k].T + c + t[k] for p in arms[j]] for k, j in enumerate(idx)]
        tg = build_targets(tarms)
        Kmax = max(len(g[0]) for g in tg)
        gt, mid, v = pad_gt(tg, Kmax)
        f, act, _ = hydra.feats(x)
        fmap = torch.cat([f.float(), act], 1)
        hl = head.heat(fmap)
        ht = heat_target([g[1] for g in tg], dev)
        l_heat = focal_heat(hl, ht, (~ig128).float())
        ctx = head.ctx(fmap)
        hld = hl.detach()
        # set A: jittered GT anchors (geometry only)
        ancA = mid + torch.randn_like(mid) * a.jitter
        hvA = sample(hld[:, None], ancA[:, :, None])[..., 0, 0]
        stA, _ = head.curves(fmap, ctx, ancA, hvA, v)
        l_geoA, chA = geo_loss(stA, head.B64, gt, v)
        # set B: predicted peaks
        ancB, hvB = topk_peaks(hld, a.K)
        mB = torch.ones(ancB.shape[:2], dtype=torch.bool, device=dev)
        stB, scB = head.curves(fmap, ctx, ancB, hvB, mB)
        # geometry assignment by anchor distance to GT mids
        dA = torch.cdist(ancB, mid).masked_fill(~v[:, None, :], 1e9)       # (N,K,Kmax)
        dmin, jmin = dA.min(2)
        asg = dmin <= a.assign
        gtB = torch.gather(gt, 1, jmin[..., None, None].expand(-1, -1, 64, 2))
        l_geoB, chB = geo_loss(stB, head.B64, gtB, asg)
        # score: Hungarian on final chamfer, one-to-one, target exp(-c/qtau)
        with torch.no_grad():
            ptsB = torch.einsum("pm,nkmc->nkpc", head.B64, stB[-1])
            tgt = torch.zeros_like(scB)
            for k in range(N):
                gk = int(v[k].sum())
                if gk == 0:
                    continue
                C = chamfer_matrix(ptsB[k], gt[k, :gk]).cpu().numpy()
                Cc = np.where(C <= 8, C, 1e6)
                ri, ci = linear_sum_assignment(Cc)
                for r_, c_ in zip(ri, ci):
                    if C[r_, c_] <= 8:
                        tgt[k, r_] = float(np.exp(-C[r_, c_] / a.qtau))
            cell = ((ancB - 1.5) / 4).round().long().clamp(0, G - 1)
            inig = ig128[torch.arange(N, device=dev)[:, None], cell[..., 1], cell[..., 0]] & (tgt == 0)
        ps = torch.sigmoid(scB)
        qfl = F.binary_cross_entropy_with_logits(scB, tgt, reduction="none") * (ps - tgt).abs() ** 2
        l_score = (qfl * (~inig).float()).sum() / (tgt > 0).float().sum().clamp(min=1)
        loss = l_heat + l_geoA + 0.5 * l_geoB + l_score
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 10.0)
        opt.step(); sched.step(); step += 1
        for kname, val in (("loss", float(loss)), ("heat", float(l_heat)), ("geoA", float(l_geoA)), ("geoB", float(l_geoB)), ("score", float(l_score)),
                           ("chA0", chA[0]), ("chA3", chA[-1]), ("chB3", chB[-1]), ("npos", float((tgt > 0).sum()) / N), ("ngt", float(v.sum()) / N)):
            agg.setdefault(kname, []).append(val)
        if step % 50 == 0:
            P(f"ep {ep} step {step}/{total} " + " ".join(f"{k} {np.mean(vv):.3f}" for k, vv in agg.items()) + f" lr {sched.get_last_lr()[0]:.2e} {time.time() - tl:.0f}s mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G")
            agg = {}
    torch.save({"head": head.state_dict(), "epoch": ep, "args": vars(a)}, out / "last.pt")
    if ep % a.val_every == 0 or ep == a.epochs:
        f1 = validate(ep)
        torch.save({"head": head.state_dict(), "epoch": ep, "args": vars(a)}, out / f"ep{ep:03d}.pt")
        if f1 > best_f1:
            best_f1 = f1; torch.save({"head": head.state_dict(), "epoch": ep, "args": vars(a), "val_f1_monitor": f1}, out / "best.pt")
P("done", time.time() - t0)
