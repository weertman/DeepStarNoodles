#!/usr/bin/env python3
"""Distillation track: train several fast fused students (YOLO26s trunk, stage-2 recipe) in ONE process from the SAME
augmented batches and ONE forward pass of the frozen H9 teacher (fused hybrid, DINOv3 ConvNeXt-B + YOLO26s neck, 640).
Each student is its own run (own weights, optimizer, EMA, log, checkpoints) and differs from the stage-2 strong-aug recipe
(control A) by exactly one distillation hypothesis:

  maps    (1) the teacher's 18 dense maps: Hydra's dense loss against its 10 activated geometry/landmark maps
              (as stage-2's Hydra-map distillation did) + a teacher-support-weighted MSE to its 8 embedding channels
  anchor  (2) the teacher's anchor heatmap as a soft target (quality-focal BCE, ignore regions excluded)
  curves  (3) the teacher's final curves and scores: the teacher's arm head is run on the student's own proposals (same
              anchors / types; proposal heat read from the teacher's maps), so every student proposal has a matched
              teacher curve and score; geometry loss to the teacher curve weighted by the teacher score, and a
              quality-focal loss to the teacher score

Students share the batch stream and the teacher outputs (paired comparison: no seed-path noise between them).
Train only on train; val only for monitoring.

    CUDA_VISIBLE_DEVICES=1 taskset -c 24-35 python train_multi.py --out ../runs --aug strong \
        --students "d1_maps:kd_maps=1,kd_emb=0.5;d2_anchor:kd_anchor=1;d3_curves:kd_curve=0.5,kd_score=1"
"""
import argparse, copy, json, math, os, sys, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from net import FusedNet, net_kwargs, sample, chamfer_matrix, bspline_basis, S
from data import load_split, Augmenter, build_targets, heat_target_batched as heat_target
from losses import hydra_loss, embedding_loss_batched, focal_heat, geo_loss_t as geo_loss
from evalcore import monitor

ap = argparse.ArgumentParser()
ap.add_argument("--trunk", default="yolo"); ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=80)
ap.add_argument("--batch", type=int, default=16); ap.add_argument("--lr", type=float, default=4e-4); ap.add_argument("--lr_bb", type=float, default=2e-4)
ap.add_argument("--llrd", type=float, default=0.8); ap.add_argument("--wd", type=float, default=0.01)
ap.add_argument("--K", type=int, default=48); ap.add_argument("--Ktip", type=int, default=16); ap.add_argument("--iters", type=int, default=2)
ap.add_argument("--c4", type=int, default=96); ap.add_argument("--hidden", type=int, default=64)
ap.add_argument("--arc_lo", type=float, default=0.3); ap.add_argument("--arc_hi", type=float, default=0.7); ap.add_argument("--jitter", type=float, default=3.0)
ap.add_argument("--onarm", type=float, default=4.0); ap.add_argument("--qtau", type=float, default=4.0); ap.add_argument("--match_spow", type=float, default=1.0)
ap.add_argument("--base_w", type=float, default=2.0); ap.add_argument("--emb_w", type=float, default=0.5); ap.add_argument("--dense_w", type=float, default=1.0)
ap.add_argument("--ema", type=float, default=0.999); ap.add_argument("--val_every", type=int, default=10)
ap.add_argument("--max_train", type=int, default=0); ap.add_argument("--max_steps", type=int, default=0); ap.add_argument("--seed", type=int, default=20261120)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--score_final", type=int, default=1); ap.add_argument("--ext", type=int, default=0); ap.add_argument("--ext_sp", type=float, default=3.0)
ap.add_argument("--aux_o2m", type=float, default=0.0); ap.add_argument("--dup_negw", type=float, default=1.0); ap.add_argument("--dup_c", type=float, default=4.0)
ap.add_argument("--evs_lr", type=float, default=1.0); ap.add_argument("--insize", type=int, default=640); ap.add_argument("--score_act", type=int, default=0)
ap.add_argument("--geoB_w", type=float, default=0.5); ap.add_argument("--score_w", type=float, default=1.0); ap.add_argument("--evid", type=int, default=0)
ap.add_argument("--aug", default="strong"); ap.add_argument("--trunk_w", default=""); ap.add_argument("--s2heads", type=int, default=0)
ap.add_argument("--distill", type=float, default=0.0)
ap.add_argument("--teacher", default="$CAMPAIGN/ours_hc/fused/ssl/best/h9_b_hydra640_ft16_ep016.pt")
ap.add_argument("--students", required=True, help='"name:k=v,k=v;name2:..." with k in kd_maps, kd_emb, kd_anchor, kd_curve, kd_score, kd_wfloor')
ap.add_argument("--init", default=""); ap.add_argument("--warm", type=int, default=500)
a = ap.parse_args()
assert a.distill == 0 and not a.init and not a.s2heads
torch.set_num_threads(a.threads)
root = Path(a.out); root.mkdir(parents=True, exist_ok=True)
KDK = ("kd_maps", "kd_emb", "kd_anchor", "kd_curve", "kd_score", "kd_wfloor")
specs = []
for item in a.students.split(";"):
    name, _, kv = item.partition(":")
    w = {k: 0.0 for k in KDK}
    for p in filter(None, kv.split(",")):
        k, _, val = p.partition("="); assert k in w, k; w[k] = float(val)
    specs.append((name.strip(), w))
mlog = open(root / f"multi_{'+'.join(n for n, _ in specs)}.log", "a")
def PM(*s):
    msg = " ".join(str(x) for x in s); print(msg, flush=True); mlog.write(msg + "\n"); mlog.flush()
PM("args", json.dumps(vars(a)))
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
PM(f"loaded train {len(TR['rows'])} val {len(VA['rows'])} in {time.time() - t0:.0f}s")
spe = len(TR["rows"]) // a.batch; total = a.max_steps or spe * a.epochs; warm = a.warm
def lr_factor(s):
    return min(1, (s + 1) / warm) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))


class Student:
    def __init__(self, name, w):
        self.name, self.w = name, w
        self.out = root / name; self.out.mkdir(parents=True, exist_ok=True)
        self.log = open(self.out / "train.log", "a")
        self.args = dict(vars(a)); self.args.update(w); self.args["out"] = str(self.out); self.args["students"] = a.students
        self.P("args", json.dumps(self.args))
        self.net = FusedNet(a.trunk, **net_kwargs(self.args)).to(dev)
        self.ema = copy.deepcopy(self.net).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        bb = {id(p) for p in self.net.trunk.parameters()}
        groups = self.net.trunk.param_groups(a.lr_bb, a.llrd) + [{"params": [p for p in self.net.parameters() if id(p) not in bb], "lr": a.lr}]
        for g in groups:
            g["base_lr"] = g["lr"]
        self.opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=a.wd)
        self.step = 0; self.agg = []; self.agg_keys = []; self.hist = []; self.n_oom = 0
        self.ema_p = list(self.ema.parameters()); self.net_p = [p.detach() for p in self.net.parameters()]
        self.ema_b = list(self.ema.buffers()); self.net_b = list(self.net.buffers())
        self.arm_kd = w["kd_curve"] > 0 or w["kd_score"] > 0
        self.P("params total", sum(p.numel() for p in self.net.parameters()), "kd", json.dumps(w))

    def P(self, *s):
        msg = " ".join(str(x) for x in s); self.log.write(msg + "\n"); self.log.flush(); print(f"[{self.name}]", msg, flush=True)


students = [Student(n, w) for n, w in specs]
NEED_T = any(any(st.w[k] > 0 for k in KDK[:5]) for st in students)
NEED_TARM = any(st.arm_kd for st in students)
aug = Augmenter(dev, profile=a.aug)
tnet = None
if NEED_T:
    _t = torch.load(a.teacher, map_location="cpu", weights_only=False)
    tnet = FusedNet(_t["args"]["trunk"], pretrained=False, **net_kwargs(_t["args"]))
    tnet.load_state_dict(_t["model"]); tnet = tnet.to(dev).eval().to(memory_format=torch.channels_last)
    for p_ in tnet.parameters():
        p_.requires_grad_(False)
    PM("KD teacher", a.teacher, "epoch", _t["epoch"], "params", sum(p_.numel() for p_ in tnet.parameters()), "arm KD", NEED_TARM)
    del _t
SW = [0.25] + [0.5 + 0.5 * (i + 1) / a.iters for i in range(a.iters)]
B64 = students[0].net.arm.B64
B100 = torch.from_numpy(bspline_basis(100)).to(dev)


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
        chf = (ch * w).sum() / n
    return tot, chf


def qfl_soft(logit, t, valid, norm):
    """quality-focal BCE to a soft target t, |p - t|^2 modulated, summed over valid entries / norm."""
    lf = logit.float(); p = torch.sigmoid(lf)
    return (F.binary_cross_entropy_with_logits(lf, t, reduction="none") * (p - t).abs() ** 2 * valid).sum() / norm


def pad_gt(tg):
    K = max(1, max(len(g) for g in tg)); N = len(tg)
    gt = torch.zeros(N, K, 64, 2); v = torch.zeros(N, K, dtype=torch.bool)
    for i, g in enumerate(tg):
        if len(g):
            gt[i, :len(g)] = torch.from_numpy(g); v[i, :len(g)] = True
    return gt.to(dev), v.to(dev)


@torch.no_grad()
def validate(st, ep):
    model = st.ema; model.eval(); cands = []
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
    st.P(f"VAL ep {ep} @8 best tau {b8[0][0]} P/R/F1 {b8[1]} (@4 there {res[(b8[0][0], 4)]}) | @4 best tau {b4[0][0]} {b4[1]}")
    return b8[1][2], b4[1][2]


def load_dense(idx):
    """uint8 dense targets + int8 instances for a batch (runs in a prefetch thread; zlib releases the GIL)."""
    return np.ascontiguousarray(TR["dense"][idx]), np.ascontiguousarray(TR["inst"][idx])


from concurrent.futures import ThreadPoolExecutor
PREF = ThreadPoolExecutor(1)


def prep(idx, fut):
    """One augmented batch + GT targets + the teacher's outputs, shared by all students."""
    N = len(idx)
    d8, i8 = fut.result()
    A, t = aug.params(N, rng)
    x = torch.from_numpy(TR["imgs"][idx]).to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
    x = aug.warp(x, A, t); x = aug.photometric(x, rng, TR["native"][idx])
    ign = None
    if any(j in TR["ign"] for j in idx):
        ign = torch.zeros(N, 1, S, S, device=dev)
        for k, j in enumerate(idx):
            if j in TR["ign"]:
                ign[k, 0] = torch.from_numpy(TR["ign"][j].copy()).to(dev).float()
    u8 = torch.from_numpy(d8).to(dev)
    ins8 = torch.from_numpy(i8).to(dev)
    tgt, ins, ig = aug.dense(u8, ins8, ign, A, t)
    if a.aug == "strong":
        x, ins, ig = aug.occlude(x, tgt, ins, ig, rng)
    c = (S - 1) / 2
    tarms = [[(p - c) @ A[k].T + c + t[k] for p in TR["arms"][j]] for k, j in enumerate(idx)]
    tg = build_targets(tarms)
    gt, v = pad_gt(tg)
    Bt = dict(N=N, x=x, tgt=tgt, ins=ins, ig=ig, tg=tg, gt=gt, v=v, kmax=max(1, int(i8.max())))   # largest arm id (augmentation only drops ids)
    if tnet is not None:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            tp4, tp8, traw18, tal = tnet.dense(x.contiguous(memory_format=torch.channels_last))
            if NEED_TARM:
                Bt["tmaps"], Bt["tctx"], _ = tnet.arm_inputs(tp4, tp8, traw18, tal)
        Bt["traw18"] = traw18.float(); Bt["tal"] = tal.float()
        if any(st.w["kd_maps"] > 0 for st in students):
            tup = F.interpolate(Bt["traw18"][:, :10], size=(S, S), mode="bilinear", align_corners=False)
            Bt["ttk"] = torch.cat([torch.sigmoid(tup[:, 0:2]), torch.tanh(tup[:, 2:4]), torch.sigmoid(tup[:, 4:10])], 1)
            del tup
    return Bt


def student_step(st, Bt, ep, bi):
    net, w = st.net, st.w
    N, x, tgt, ins, ig, tg, gt, v = (Bt[k] for k in ("N", "x", "tgt", "ins", "ig", "tg", "gt", "v"))
    z = torch.zeros((), device=dev); l_kdm = l_kde = l_kda = l_kdc = l_kds = kd_ch = z
    with torch.autocast("cuda", dtype=torch.bfloat16):
        p4, p8, raw18, al = net.dense(x)
        maps, ctx, _ = net.arm_inputs(p4, p8, raw18, al)
    Gw = al.shape[-1]
    up = F.interpolate(raw18.float(), size=(S, S), mode="bilinear", align_corners=False)
    l_hydra, parts = hydra_loss(up[:, :10], tgt, ignore_mask=ig)
    if w["kd_maps"] > 0:
        l_kdm, _ = hydra_loss(up[:, :10], Bt["ttk"], ignore_mask=ig)
    ramp = min(1.0, (ep - 1 + bi / spe) / 4.0)
    l_emb = embedding_loss_batched(up[:, 10:18], ins, Bt["kmax"])
    mids = [0.5 * (g[:, 31] + g[:, 32]) if len(g) else np.zeros((0, 2), np.float32) for g in tg]
    ht = heat_target(mids, Gw, dev)
    igG = (F.adaptive_max_pool2d(ig, Gw)[:, 0] > 0).float()
    l_heat = focal_heat(al.float(), ht, 1 - igG)
    if w["kd_emb"] > 0:      # stride-4 embedding maps (student and teacher share the grid at 640 input), teacher-support weighted
        traw18 = Bt["traw18"]; assert traw18.shape[-1] == Gw
        we = torch.sigmoid(traw18[:, 0]) * (1 - igG)
        l_kde = (we * (raw18[:, 10:18].float() - traw18[:, 10:18]).pow(2).sum(1)).sum() / we.sum().clamp(min=1)
    if w["kd_anchor"] > 0:
        assert Bt["tal"].shape[-1] == Gw
        l_kda = qfl_soft(al, torch.sigmoid(Bt["tal"]), 1 - igG, (ht >= 0.999).float().sum().clamp(min=1))
    hld = al.detach().float()
    with torch.autocast("cuda", dtype=torch.bfloat16):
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
        ancB, hvB, ptB = net.proposals(al, raw18)
        mB = torch.ones(ancB.shape[:2], dtype=torch.bool, device=dev)
        stB, scB = net.arm(maps, ctx, ancB, hvB, ptB, mB)
    l_geoA, chA = geo_loss(stA, B64, gtA, vA, SW, a.base_w)
    if st.arm_kd:   # the teacher's arm head on the student's own proposals (same anchors / types; heat read from the teacher's maps)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            hvT = torch.where(ptB > 0, sample(Bt["traw18"][:, 9:10], ancB[:, :, None])[..., 0, 0], sample(Bt["tal"][:, None], ancB[:, :, None])[..., 0, 0])
            stT, scT = tnet.arm(Bt["tmaps"], Bt["tctx"], ancB, hvT, ptB, mB)
        tpts = torch.einsum("pm,nkmc->nkpc", B64, stT[-1].float()); pT = torch.sigmoid(scT.float())
    dpt = torch.cdist(ancB, gt.reshape(N, -1, 2)).reshape(N, ancB.shape[1], Kg, 64).min(-1).values
    dpt = dpt.masked_fill(~v[:, None, :], 1e9)
    dmin, jmin = dpt.min(2)
    asg = dmin <= a.onarm
    gtB = torch.gather(gt, 1, jmin[..., None, None].expand(-1, -1, 64, 2))
    l_geoB, chB = geo_loss(stB, B64, gtB, asg, SW, a.base_w)
    with torch.no_grad():
        # score targets: per-image score-aware Hungarian matching (as train.py), with ONE device->host copy for the batch
        ptsB = torch.einsum("pm,nkmc->nkpc", B64, stB[-1].float())
        Kp = ptsB.shape[1]
        Dm = torch.cdist(ptsB.reshape(N, Kp * 64, 2), gt.reshape(N, Kg * 64, 2)).reshape(N, Kp, 64, Kg, 64)
        Call = 0.5 * (Dm.min(4).values.mean(2) + Dm.min(2).values.mean(3))          # (N,Kp,Kg) = chamfer_matrix per image
        del Dm
        cmin = torch.where(v.any(1)[:, None], Call.masked_fill(~v[:, None, :], float("inf")).min(2).values, torch.full_like(Call[:, :, 0], 1e9))
        Cn, skn, gkn = Call.cpu().numpy(), torch.sigmoid(scB.detach().float()).cpu().numpy(), v.sum(1).cpu().numpy()
        qtn = np.zeros((N, Kp), np.float32)
        for k in range(N):
            gk = int(gkn[k])
            if gk == 0:
                continue
            C = Cn[k, :, :gk]; sk = skn[k][:, None]
            metric = np.exp(-C / a.qtau) * sk ** a.match_spow
            ri, ci = linear_sum_assignment(np.where(C <= 8, -metric, 1e6))
            for r_, c_ in zip(ri, ci):
                if C[r_, c_] <= 8:
                    qtn[k, r_] = float(np.exp(-C[r_, c_] / a.qtau))
        qt = torch.from_numpy(qtn).to(dev)
        cell = ((ancB + 0.5) / (S / Gw) - 0.5).round().long().clamp(0, Gw - 1)
        ig_cell = igG[torch.arange(N, device=dev)[:, None], cell[..., 1], cell[..., 0]] > 0
        inig = ig_cell & (qt == 0)
    if st.arm_kd:
        vT = (~ig_cell).float()
        if w["kd_curve"] > 0:
            l_kdc, kd_ch = geo_loss_w(stB, B64, tpts, torch.clamp(pT, min=w["kd_wfloor"]) * vT, SW, a.base_w)
        if w["kd_score"] > 0:
            l_kds = qfl_soft(scB, pT, vT, pT.mul(vT).sum().clamp(min=1))
    scf = scB.float(); ps = torch.sigmoid(scf)
    qfl = F.binary_cross_entropy_with_logits(scf, qt, reduction="none") * (ps - qt).abs() ** 2
    wneg = torch.where((qt == 0) & (cmin <= a.dup_c), torch.full_like(qt, a.dup_negw), torch.ones_like(qt))
    l_score = (qfl * (~inig).float() * wneg).sum() / (qt > 0).float().sum().clamp(min=1)
    loss = (a.dense_w * (l_hydra + a.emb_w * ramp * l_emb) + w["kd_maps"] * l_kdm + w["kd_emb"] * l_kde + w["kd_anchor"] * l_kda
            + w["kd_curve"] * l_kdc + w["kd_score"] * l_kds + l_heat + l_geoA + a.geoB_w * l_geoB + a.score_w * l_score)
    st.opt.zero_grad(set_to_none=True)
    loss.backward()
    gnorm = torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
    st.opt.step(); st.step += 1
    with torch.no_grad():
        d = min(a.ema, (1 + st.step) / (10 + st.step))
        torch._foreach_mul_(st.ema_p, d); torch._foreach_add_(st.ema_p, st.net_p, alpha=1 - d)   # = per-tensor mul_ / add_
        for be, bn in zip(st.ema_b, st.net_b):
            be.copy_(bn)
    vals = dict(kdm=l_kdm, kde=l_kde, kda=l_kda, kdc=l_kdc, kds=l_kds, kdch=kd_ch, loss=loss, hydra=l_hydra, emb=l_emb, heat=l_heat,
                geoA=l_geoA, geoB=l_geoB, score=l_score, chAf=chA[-1], chBf=chB[-1], onarm=asg.float().sum() / N, npos=(qt > 0).float().sum() / N,
                gn=gnorm)
    st.agg.append(torch.stack([torch.as_tensor(v_, device=dev, dtype=torch.float32).detach().reshape(()) for v_ in vals.values()]))
    st.agg_keys = list(vals)        # logged as means every 50 steps (one host sync then, not ~20 per step)


step = 0; tl = time.time()
for st in students:
    st.net.train()
for ep in range(1, a.epochs + 1):
    perm = rng.permutation(len(TR["rows"]))
    idxs = [np.sort(perm[bi * a.batch:(bi + 1) * a.batch]) for bi in range(spe)]
    fut = PREF.submit(load_dense, idxs[0])
    for bi in range(spe):
        if a.max_steps and step >= a.max_steps:
            break
        idx = idxs[bi]; cur = fut
        if bi + 1 < spe:
            fut = PREF.submit(load_dense, idxs[bi + 1])      # prefetch the next batch's targets while this one trains
        try:
            Bt = prep(idx, cur)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache(); PM(f"OOM in prep at step {step}; batch skipped"); time.sleep(5); continue
        if os.environ.get("KD_PROFILE") and step == 10:
            prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]); prof.__enter__()
        for st in students:
            for g in st.opt.param_groups:
                g["lr"] = g["base_lr"] * lr_factor(st.step)
            try:
                student_step(st, Bt, ep, bi)
            except torch.OutOfMemoryError:
                st.opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); st.n_oom += 1
                st.P(f"OOM at step {st.step} (total {st.n_oom}); batch skipped"); time.sleep(5)
        del Bt
        step += 1
        if os.environ.get("KD_PROFILE") and step == 14:
            torch.cuda.synchronize(); prof.__exit__(None, None, None)
            print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=35), flush=True)
            print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=25), flush=True)
            sys.exit(0)
        if step % 50 == 0:
            for st in students:
                if st.agg:
                    mv = torch.stack(st.agg).mean(0).tolist()
                    st.P(f"ep {ep} step {st.step}/{total} " + " ".join(f"{k} {v_:.3f}" for k, v_ in zip(st.agg_keys, mv))
                         + f" lr {st.opt.param_groups[-1]['lr']:.2e} {time.time() - tl:.0f}s mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G")
                st.agg = []
    for st in students:
        sd = {"model": st.ema.state_dict(), "epoch": ep, "args": st.args}
        torch.save(sd, st.out / "last.pt")
        if ep % a.val_every == 0 or ep == a.epochs or (a.max_steps and step >= a.max_steps):
            f8, f4 = validate(st, ep)
            st.hist.append(dict(epoch=ep, f1_8=f8, f1_4=f4, step=st.step, wall_s=round(time.time() - t0)))
            torch.save(sd, st.out / f"ep{ep:03d}.pt")
            (st.out / "monitor.json").write_text(json.dumps(st.hist, indent=1))
            st.net.train()
    PM(f"epoch {ep} done {time.time() - t0:.0f}s")
    if a.max_steps and step >= a.max_steps:
        break
for st in students:
    st.P("done", round(time.time() - t0), "s")
PM("done", round(time.time() - t0), "s")
