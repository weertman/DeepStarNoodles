#!/usr/bin/env python3
"""Train the stage-1 fused network end to end (trunk + Hydra's dense heads + anchor heatmap + arm head) on train only.
Val is used for monitoring and snapshot selection only.

    CUDA_VISIBLE_DEVICES=0 taskset -c 48-63 python train.py --trunk dino_t --out ../runs/t1 --epochs 40
"""
import argparse, copy, json, math, sys, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from net import FusedNet, net_kwargs, sample, chamfer_matrix, bspline_basis, S
from data import load_split, Augmenter, build_targets, heat_target
from losses import hydra_loss, embedding_loss, focal_heat, geo_loss
from evalcore import monitor

ap = argparse.ArgumentParser()
ap.add_argument("--trunk", default="dino_t"); ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--batch", type=int, default=16); ap.add_argument("--lr", type=float, default=4e-4); ap.add_argument("--lr_bb", type=float, default=5e-5)
ap.add_argument("--llrd", type=float, default=0.8); ap.add_argument("--wd", type=float, default=0.01)
ap.add_argument("--K", type=int, default=48); ap.add_argument("--Ktip", type=int, default=16); ap.add_argument("--iters", type=int, default=2)
ap.add_argument("--c4", type=int, default=96); ap.add_argument("--hidden", type=int, default=64)
ap.add_argument("--arc_lo", type=float, default=0.3); ap.add_argument("--arc_hi", type=float, default=0.7); ap.add_argument("--jitter", type=float, default=3.0)
ap.add_argument("--onarm", type=float, default=4.0, help="set-B geometry: proposal within this distance (px) of a GT arm")
ap.add_argument("--qtau", type=float, default=2.0, help="score target exp(-chamfer/qtau)")
ap.add_argument("--match_spow", type=float, default=0.0, help="0 = Hungarian on Chamfer; >0 = maximise exp(-C/qtau) * score^spow")
ap.add_argument("--base_w", type=float, default=2.0); ap.add_argument("--emb_w", type=float, default=0.5); ap.add_argument("--dense_w", type=float, default=1.0)
ap.add_argument("--ema", type=float, default=0.999); ap.add_argument("--val_every", type=int, default=5)
ap.add_argument("--max_train", type=int, default=0); ap.add_argument("--max_steps", type=int, default=0); ap.add_argument("--seed", type=int, default=20261120)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--score_final", type=int, default=0, help="1 = score from features along the final curve")
ap.add_argument("--ext", type=int, default=0, help="refiner also samples this many points past each curve end"); ap.add_argument("--ext_sp", type=float, default=3.0)
ap.add_argument("--aux_o2m", type=float, default=0.0, help=">0: weight of a one-to-many auxiliary score head (all curves within 8 px of a GT arm, target exp(-C/qtau))")
ap.add_argument("--dup_negw", type=float, default=1.0, help="score-loss weight of unmatched proposals whose curve lies within --dup_c px (Chamfer) of a GT arm")
ap.add_argument("--dup_c", type=float, default=4.0)
ap.add_argument("--evs_lr", type=float, default=1.0, help="lr multiplier for the new evidence score branch")
ap.add_argument("--insize", type=int, default=640, help="YOLO trunk input size (the 512 crop is resized to this)")
ap.add_argument("--score_act", type=int, default=0, help="1 = score block reads only the 19 activated dense maps (fresh sref + score MLP)")
ap.add_argument("--geoB_w", type=float, default=0.5, help="weight of the geometry loss on the network's own on-arm proposals")
ap.add_argument("--score_w", type=float, default=1.0, help="weight of the score loss")
ap.add_argument("--evid", type=int, default=0, help="1 = residual score branch on rescorer-style evidence from the dense maps")
ap.add_argument("--aug", default="hydra", help="hydra (stage-1 recipe) | strong (stage-2 hypothesis a)")
ap.add_argument("--trunk_w", default="", help="YOLO trunk init weights (default: the e012 YOLO26s-pose fit on train)")
ap.add_argument("--s2heads", type=int, default=0, help="1 = geometry + landmark heads at stride 2 (stage-2 hypothesis d)")
ap.add_argument("--distill", type=float, default=0.0, help=">0: weight of Hydra's dense loss against the published Hydra's activated maps on the same augmented batch")
ap.add_argument("--teacher", default="$CAMPAIGN/ours_hc/fused/ssl/best/h9_b_hydra640_ft16_ep016.pt",
                help="frozen teacher checkpoint (H9 fused hybrid); used when any --kd_* weight is > 0")
ap.add_argument("--kd_maps", type=float, default=0.0, help="(1) weight of Hydra's dense loss against the teacher's 10 activated geometry/landmark maps")
ap.add_argument("--kd_emb", type=float, default=0.0, help="(1) weight of the teacher-support-weighted MSE to the teacher's 8 embedding channels")
ap.add_argument("--kd_anchor", type=float, default=0.0, help="(2) weight of the soft (quality-focal) loss to the teacher's anchor heatmap")
ap.add_argument("--kd_curve", type=float, default=0.0, help="(3) weight of the geometry loss to the teacher's final curves on the student's proposals (weighted by teacher score)")
ap.add_argument("--kd_score", type=float, default=0.0, help="(3) weight of the quality-focal loss to the teacher's scores on the student's proposals")
ap.add_argument("--kd_wfloor", type=float, default=0.0, help="(3) curve-target weight = max(teacher score, floor)")
ap.add_argument("--init", default="", help="initialise all weights from this checkpoint (fine-tune)"); ap.add_argument("--warm", type=int, default=500)
a = ap.parse_args()
torch.set_num_threads(a.threads)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
log = open(out / "train.log", "a")
def P(*s):
    msg = " ".join(str(x) for x in s); print(msg, flush=True); log.write(msg + "\n"); log.flush()
P("args", json.dumps(vars(a)))
dev = torch.device("cuda")
rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
t0 = time.time()
TR = load_split("train", dense=True)
VA = load_split("val")
if a.max_train:
    for k in ("rows", "imgs", "arms", "dense", "inst", "native"):
        TR[k] = TR[k][:a.max_train]
    TR["ign"] = {k: v for k, v in TR["ign"].items() if k < a.max_train}
vgts = [[np.asarray(g, np.float32) for g in r["arms_gt"]] for r in VA["rows"]]
P(f"loaded train {len(TR['rows'])} val {len(VA['rows'])} in {time.time() - t0:.0f}s")

net = FusedNet(a.trunk, **net_kwargs(vars(a))).to(dev)
if a.init:
    _sd = torch.load(a.init, map_location="cpu", weights_only=False)["model"]
    _own = net.state_dict()
    _sd = {k: v for k, v in _sd.items() if not (k in _own and _own[k].shape != v.shape) and not (a.score_act and (k.startswith("arm.sref.") or k.startswith("arm.score.")))}
    _miss = net.load_state_dict(_sd, strict=False); P("init from", a.init, "missing", _miss.missing_keys[:6], "unexpected", _miss.unexpected_keys[:6])
ema = copy.deepcopy(net).eval()
for p in ema.parameters():
    p.requires_grad_(False)
n_par = sum(p.numel() for p in net.parameters())
P("params total", n_par, "trunk", sum(p.numel() for p in net.trunk.parameters()), "arm head", sum(p.numel() for p in net.arm.parameters()))
bb_ids = {id(p) for p in net.trunk.parameters()}
_newp = (list(net.arm.evs.parameters()) if net.arm.evs is not None else []) + ((list(net.arm.sref.parameters()) + list(net.arm.score.parameters())) if a.score_act else [])
ev_ids = {id(p) for p in _newp}
groups = net.trunk.param_groups(a.lr_bb, a.llrd) + [{"params": [p for p in net.parameters() if id(p) not in bb_ids and id(p) not in ev_ids], "lr": a.lr}]
if ev_ids:
    groups.append({"params": _newp, "lr": a.lr * a.evs_lr})
for g in groups:
    g["base_lr"] = g["lr"]
opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=a.wd)
spe = len(TR["rows"]) // a.batch; total = a.max_steps or spe * a.epochs; warm = a.warm
def lr_factor(s):
    return min(1, (s + 1) / warm) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
aug = Augmenter(dev, profile=a.aug)
teacher = None
if a.distill > 0:
    sys.path.insert(0, "$CAMPAIGN/core_snapshot")
    from deepstarnoodles.hydra import HydraPredictor, HydraInferConfig
    teacher = HydraPredictor(Path("$DSN_REPO/MODELS/hydra.pt"), HydraInferConfig(device="cuda", amp=True)).model.eval()
    for p_ in teacher.parameters():
        p_.requires_grad_(False)
    P("teacher: published hydra.pt", sum(p_.numel() for p_ in teacher.parameters()), "params")
KD = a.kd_maps > 0 or a.kd_emb > 0 or a.kd_anchor > 0 or a.kd_curve > 0 or a.kd_score > 0
KD_ARM = a.kd_curve > 0 or a.kd_score > 0
tnet = None
if KD:
    _t = torch.load(a.teacher, map_location="cpu", weights_only=False)
    tnet = FusedNet(_t["args"]["trunk"], pretrained=False, **net_kwargs(_t["args"]))
    tnet.load_state_dict(_t["model"]); tnet = tnet.to(dev).eval().to(memory_format=torch.channels_last)
    for p_ in tnet.parameters():
        p_.requires_grad_(False)
    P("KD teacher", a.teacher, "epoch", _t["epoch"], "params", sum(p_.numel() for p_ in tnet.parameters()), "arm KD", KD_ARM)
    del _t


def geo_loss_w(stages, b64, tpts, w, weights, base_w=2.0):
    """geo_loss with a soft per-proposal weight w (N,K) and target points tpts (N,K,64,2) (teacher curves)."""
    tot = 0.0; n = w.sum().clamp(min=1e-3); chf = 0.0
    for sw, c in zip(weights, stages):
        pts = torch.einsum("pm,nkmc->nkpc", b64, c.float())
        D = torch.cdist(pts.flatten(0, 1), tpts.flatten(0, 1))
        ch = 0.5 * (D.min(2).values.mean(1) + D.min(1).values.mean(1)).reshape(w.shape)
        base = (pts[:, :, 0] - tpts[:, :, 0]).norm(dim=-1); tip = (pts[:, :, -1] - tpts[:, :, -1]).norm(dim=-1)
        ordl = (pts - tpts).norm(dim=-1).mean(-1)
        l = (ch + base_w * base + tip + 0.25 * ordl) / 8
        tot = tot + sw * (l * w).sum() / n
        chf = float((ch * w).sum() / n)
    return tot, chf


def qfl_soft(logit, t, valid, norm):
    """quality-focal BCE to a soft target t, |p - t|^2 modulated, summed over valid entries / norm."""
    lf = logit.float(); p = torch.sigmoid(lf)
    return (F.binary_cross_entropy_with_logits(lf, t, reduction="none") * (p - t).abs() ** 2 * valid).sum() / norm
SW = [0.25] + [0.5 + 0.5 * (i + 1) / a.iters for i in range(a.iters)]
B64 = net.arm.B64
Gw = None


def pad_gt(tg):
    K = max(1, max(len(g) for g in tg)); N = len(tg)
    gt = torch.zeros(N, K, 64, 2); v = torch.zeros(N, K, dtype=torch.bool)
    for i, g in enumerate(tg):
        if len(g):
            gt[i, :len(g)] = torch.from_numpy(g); v[i, :len(g)] = True
    return gt.to(dev), v.to(dev)


@torch.no_grad()
def validate(model, ep):
    model.eval(); cands = []
    for i in range(0, len(VA["rows"]), 16):
        x = torch.from_numpy(VA["imgs"][i:i + 16]).to(dev).permute(0, 3, 1, 2).float() / 255
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, _, ctrl, sc = model.infer(x)
        pts = torch.einsum("pm,nkmc->nkpc", B100, ctrl)
        for k in range(x.shape[0]):
            cands.append((pts[k].cpu().numpy(), sc[k].cpu().numpy()))
    res = monitor(cands, vgts)
    b8 = max(((k, v) for k, v in res.items() if k[1] == 8), key=lambda kv: kv[1][2])
    b4 = max(((k, v) for k, v in res.items() if k[1] == 4), key=lambda kv: kv[1][2])
    P(f"VAL ep {ep} @8 best tau {b8[0][0]} P/R/F1 {b8[1]} (@4 there {res[(b8[0][0], 4)]}) | @4 best tau {b4[0][0]} {b4[1]}")
    return b8[1][2], b4[1][2]


B100 = torch.from_numpy(bspline_basis(100)).to(dev)
def train_step(idx, ep, bi):
    global step
    idx = np.sort(perm[bi * a.batch:(bi + 1) * a.batch]); N = len(idx)
    A, t = aug.params(N, rng)
    x = torch.from_numpy(TR["imgs"][idx]).to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
    x = aug.warp(x, A, t); x = aug.photometric(x, rng, TR["native"][idx])
    ign = None
    if any(j in TR["ign"] for j in idx):
        ign = torch.zeros(N, 1, S, S, device=dev)
        for k, j in enumerate(idx):
            if j in TR["ign"]:
                ign[k, 0] = torch.from_numpy(TR["ign"][j].copy()).to(dev).float()
    u8 = torch.from_numpy(np.ascontiguousarray(TR["dense"][idx])).to(dev)
    ins8 = torch.from_numpy(np.ascontiguousarray(TR["inst"][idx])).to(dev)
    tgt, ins, ig = aug.dense(u8, ins8, ign, A, t)
    if a.aug == "strong":
        x, ins, ig = aug.occlude(x, tgt, ins, ig, rng)
    l_dist = torch.zeros((), device=dev)
    z = torch.zeros((), device=dev); l_kdm = l_kde = l_kda = l_kdc = l_kds = z; kd_ch = 0.0
    if tnet is not None:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            xt = x.contiguous(memory_format=torch.channels_last)
            tp4, tp8, traw18, tal = tnet.dense(xt)
            if KD_ARM:
                tmaps, tctx, _ = tnet.arm_inputs(tp4, tp8, traw18, tal)
        traw18 = traw18.float(); tal = tal.float()
    if teacher is not None:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            traw = teacher(x).float()
        if traw.shape[-1] != S:
            traw = F.interpolate(traw, size=(S, S), mode="bilinear", align_corners=False)
        tt = torch.cat([torch.sigmoid(traw[:, 0:2]), torch.tanh(traw[:, 2:4]), torch.sigmoid(traw[:, 4:10])], 1)
    c = (S - 1) / 2
    tarms = [[(p - c) @ A[k].T + c + t[k] for p in TR["arms"][j]] for k, j in enumerate(idx)]
    tg = build_targets(tarms)
    gt, v = pad_gt(tg)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        p4, p8, raw18, al = net.dense(x)
        maps, ctx, _ = net.arm_inputs(p4, p8, raw18, al)
    Gw = al.shape[-1]
    # ---- dense losses (Hydra's, at full resolution like Hydra)
    up = F.interpolate(raw18.float(), size=(S, S), mode="bilinear", align_corners=False)
    l_hydra, parts = hydra_loss(up[:, :10], tgt, ignore_mask=ig)
    if teacher is not None:
        l_dist, _ = hydra_loss(up[:, :10], tt, ignore_mask=ig)
    if a.kd_maps > 0:
        tup = F.interpolate(traw18[:, :10], size=(S, S), mode="bilinear", align_corners=False)
        ttk = torch.cat([torch.sigmoid(tup[:, 0:2]), torch.tanh(tup[:, 2:4]), torch.sigmoid(tup[:, 4:10])], 1)
        l_kdm, _ = hydra_loss(up[:, :10], ttk, ignore_mask=ig)
        del tup, ttk
    ramp = 1.0 if a.init else min(1.0, (ep - 1 + bi / spe) / 4.0)                          # Hydra's 4-epoch embedding warm-up
    l_emb = embedding_loss(up[:, 10:18], ins)
    # ---- anchor heatmap (mid point, CenterNet focal)
    mids = [0.5 * (g[:, 31] + g[:, 32]) if len(g) else np.zeros((0, 2), np.float32) for g in tg]
    ht = heat_target(mids, Gw, dev)
    igG = (F.adaptive_max_pool2d(ig, Gw)[:, 0] > 0).float()
    l_heat = focal_heat(al.float(), ht, 1 - igG)
    if a.kd_emb > 0:   # stride-4 embedding maps (student and teacher share the 128x128 grid), weighted by the teacher's support
        we = torch.sigmoid(traw18[:, 0]) * (1 - igG)
        l_kde = (we * (raw18[:, 10:18].float() - traw18[:, 10:18]).pow(2).sum(1)).sum() / we.sum().clamp(min=1)
    if a.kd_anchor > 0:
        l_kda = qfl_soft(al, torch.sigmoid(tal), 1 - igG, (ht >= 0.999).float().sum().clamp(min=1))
    hld = al.detach().float()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # ---- set A: GT arms, anchors at a random arc fraction (+ jitter) and, with tip proposals, at the jittered tip
        Kg = gt.shape[1]
        u = torch.empty(N, Kg, device=dev).uniform_(a.arc_lo, a.arc_hi) * 63
        lo = u.floor().long().clamp(0, 62); fr = (u - lo)[..., None]
        gl = torch.gather(gt, 2, lo[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
        gh = torch.gather(gt, 2, (lo + 1)[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
        ancA = gl * (1 - fr) + gh * fr + torch.randn(N, Kg, 2, device=dev) * a.jitter
        ptA = torch.zeros(N, Kg, device=dev); gtA = gt; vA = v
        if a.Ktip > 0:
            ancA = torch.cat([ancA, gt[:, :, -1] + torch.randn(N, Kg, 2, device=dev) * 2.0], 1)
            ptA = torch.cat([ptA, torch.ones_like(ptA)], 1); gtA = torch.cat([gt, gt], 1); vA = torch.cat([v, v], 1)
        hvA = torch.where(ptA > 0, sample(raw18[:, 9:10].detach().float(), ancA[:, :, None])[..., 0, 0],
                          sample(hld[:, None], ancA[:, :, None])[..., 0, 0])
        stA, _ = net.arm(maps, ctx, ancA, hvA, ptA, vA)
        # ---- set B: the network's own proposals
        ancB, hvB, ptB = net.proposals(al, raw18)
        mB = torch.ones(ancB.shape[:2], dtype=torch.bool, device=dev)
        stB, scB = net.arm(maps, ctx, ancB, hvB, ptB, mB)
        s2B = net.arm.s2
    l_geoA, chA = geo_loss(stA, B64, gtA, vA, SW, a.base_w)
    if KD_ARM:   # the teacher's arm head on the student's own proposals (same anchors / types; heat read from the teacher's maps)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            hvT = torch.where(ptB > 0, sample(traw18[:, 9:10], ancB[:, :, None])[..., 0, 0], sample(tal[:, None], ancB[:, :, None])[..., 0, 0])
            stT, scT = tnet.arm(tmaps, tctx, ancB, hvT, ptB, mB)
        tpts = torch.einsum("pm,nkmc->nkpc", B64, stT[-1].float()); pT = torch.sigmoid(scT.float())
    # geometry for proposals lying on a GT arm (nearest arm within a.onarm px)
    dpt = torch.cdist(ancB, gt.reshape(N, -1, 2)).reshape(N, ancB.shape[1], Kg, 64).min(-1).values
    dpt = dpt.masked_fill(~v[:, None, :], 1e9)
    dmin, jmin = dpt.min(2)
    asg = dmin <= a.onarm
    gtB = torch.gather(gt, 1, jmin[..., None, None].expand(-1, -1, 64, 2))
    l_geoB, chB = geo_loss(stB, B64, gtB, asg, SW, a.base_w)
    with torch.no_grad():
        ptsB = torch.einsum("pm,nkmc->nkpc", B64, stB[-1].float())
        qt = torch.zeros_like(scB, dtype=torch.float32); qt2 = torch.zeros_like(qt); cmin = torch.full_like(qt, 1e9)
        for k in range(N):
            gk = int(v[k].sum())
            if gk == 0:
                continue
            Ct = chamfer_matrix(ptsB[k], gt[k, :gk]); C = Ct.cpu().numpy(); cmin[k] = Ct.min(1).values.float()
            if s2B is not None:
                cm = Ct.min(1).values
                qt2[k] = torch.where(cm <= 8, torch.exp(-cm / a.qtau), torch.zeros_like(cm))
            if a.match_spow > 0:
                # score-aware one-to-one matching (TAL / YOLO26-style align metric q * s^spow): among near-identical
                # curves on one arm the network's own top-scored one becomes the positive, so the choice is learnable
                sk = torch.sigmoid(scB[k].detach().float()).cpu().numpy()[:, None]
                metric = np.exp(-C / a.qtau) * sk ** a.match_spow
                ri, ci = linear_sum_assignment(np.where(C <= 8, -metric, 1e6))
            else:
                ri, ci = linear_sum_assignment(np.where(C <= 8, C, 1e6))
            for r_, c_ in zip(ri, ci):
                if C[r_, c_] <= 8:
                    qt[k, r_] = float(np.exp(-C[r_, c_] / a.qtau))
        cell = ((ancB + 0.5) / (S / Gw) - 0.5).round().long().clamp(0, Gw - 1)
        ig_cell = igG[torch.arange(N, device=dev)[:, None], cell[..., 1], cell[..., 0]] > 0
        inig = ig_cell & (qt == 0)
    if KD_ARM:
        vT = (~ig_cell).float()
        if a.kd_curve > 0:
            l_kdc, kd_ch = geo_loss_w(stB, B64, tpts, torch.clamp(pT, min=a.kd_wfloor) * vT, SW, a.base_w)
        if a.kd_score > 0:
            l_kds = qfl_soft(scB, pT, vT, pT.mul(vT).sum().clamp(min=1))
    scf = scB.float(); ps = torch.sigmoid(scf)
    qfl = F.binary_cross_entropy_with_logits(scf, qt, reduction="none") * (ps - qt).abs() ** 2
    wneg = torch.where((qt == 0) & (cmin <= a.dup_c), torch.full_like(qt, a.dup_negw), torch.ones_like(qt))
    l_score = (qfl * (~inig).float() * wneg).sum() / (qt > 0).float().sum().clamp(min=1)
    if s2B is not None:
        s2f = s2B.float(); ps2 = torch.sigmoid(s2f)
        q2 = F.binary_cross_entropy_with_logits(s2f, qt2, reduction="none") * (ps2 - qt2).abs() ** 2
        l_score = l_score + a.aux_o2m * (q2 * (~(ig_cell & (qt2 == 0))).float()).sum() / (qt2 > 0).float().sum().clamp(min=1)
    loss = a.dense_w * (l_hydra + a.emb_w * ramp * l_emb) + a.distill * l_dist + a.kd_maps * l_kdm + a.kd_emb * l_kde + a.kd_anchor * l_kda + a.kd_curve * l_kdc + a.kd_score * l_kds + l_heat + l_geoA + a.geoB_w * l_geoB + a.score_w * l_score
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gnorm = torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
    opt.step(); step += 1
    with torch.no_grad():
        d = min(a.ema, (1 + step) / (10 + step))
        for pe, pn in zip(ema.parameters(), net.parameters()):
            pe.mul_(d).add_(pn.detach(), alpha=1 - d)
        for be, bn in zip(ema.buffers(), net.buffers()):
            be.copy_(bn)
    return dict(kdm=l_kdm, kde=l_kde, kda=l_kda, kdc=l_kdc, kds=l_kds, kdch=kd_ch, l_dist=l_dist, loss=loss, l_hydra=l_hydra, l_emb=l_emb, l_heat=l_heat, l_geoA=l_geoA, l_geoB=l_geoB, l_score=l_score, chA=chA, chB=chB, asg=asg, qt=qt, v=v, parts=parts, gnorm=gnorm, N=N)


step = 0; tl = time.time(); agg = {}; hist = []; n_oom = 0
net.train()
for ep in range(1, a.epochs + 1):
    perm = rng.permutation(len(TR["rows"]))
    for bi in range(spe):
        if a.max_steps and step >= a.max_steps:
            break
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * lr_factor(step)
        idx = np.sort(perm[bi * a.batch:(bi + 1) * a.batch])
        try:
            R = train_step(idx, ep, bi)
        except torch.OutOfMemoryError:
            opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); n_oom += 1
            P(f"OOM at step {step} (total {n_oom}); batch skipped"); time.sleep(5); continue
        loss, l_hydra, l_emb, l_heat, l_geoA, l_geoB, l_score = (R[k] for k in ("loss", "l_hydra", "l_emb", "l_heat", "l_geoA", "l_geoB", "l_score"))
        chA, chB, asg, qt, v, parts, gnorm, N = (R[k] for k in ("chA", "chB", "asg", "qt", "v", "parts", "gnorm", "N"))
        kdl = tuple((k_, float(R[k_])) for k_ in ("kdm", "kde", "kda", "kdc", "kds", "kdch")) if tnet is not None else ()
        for kname, val in kdl + (("dist", float(R["l_dist"])), ("loss", float(loss)), ("hydra", float(l_hydra)), ("emb", float(l_emb)), ("heat", float(l_heat)),
                           ("geoA", float(l_geoA)), ("geoB", float(l_geoB)), ("score", float(l_score)), ("chA0", chA[0]), ("chAf", chA[-1]),
                           ("chBf", chB[-1]), ("onarm", float(asg.float().sum()) / N), ("npos", float((qt > 0).sum()) / N), ("ngt", float(v.sum()) / N),
                           ("sup", parts["support_loss"]), ("cl", parts["centerline_loss"]), ("ept", parts["endpoint_loss"]), ("gn", float(gnorm))):
            agg.setdefault(kname, []).append(val)
        if step % 50 == 0:
            P(f"ep {ep} step {step}/{total} " + " ".join(f"{k} {np.mean(vv):.3f}" for k, vv in agg.items())
              + f" lr {opt.param_groups[-1]['lr']:.2e} {time.time() - tl:.0f}s mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G")
            agg = {}
    sd = {"model": ema.state_dict(), "epoch": ep, "args": vars(a)}
    torch.save(sd, out / "last.pt")
    if ep % a.val_every == 0 or ep == a.epochs or (a.max_steps and step >= a.max_steps):
        f8, f4 = validate(ema, ep)
        hist.append(dict(epoch=ep, f1_8=f8, f1_4=f4, step=step, wall_s=round(time.time() - t0)))
        torch.save(sd, out / f"ep{ep:03d}.pt")
        (out / "monitor.json").write_text(json.dumps(hist, indent=1))
    if a.max_steps and step >= a.max_steps:
        break
P("done", round(time.time() - t0), "s")
