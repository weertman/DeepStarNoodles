#!/usr/bin/env python3
"""Temporal score-consistency + equivariance self-training of H9's score branch (arm.sref + arm.score only).

L = L_sup + lam_t * L_tc + lam_e * L_eq on cached score-branch inputs (build_feats.py; frozen geometry => proposals and
curves are identical for student and teacher).
  L_sup  train.py's score loss on its own proposals (set B) of augmented labelled TRAIN crops: score-aware one-to-one
         Hungarian (metric exp(-C/qtau) * s^spow, C <= 8 px, qtau 4, spow 1 = H9's args), quality-focal BCE, ignore-cell
         negatives dropped, normalised by the positives (dup_negw = 1 -> no extra weight). The only H9 loss term that
         reaches the trainable parameters.
  L_tc   EMA teacher (decay 0.999) on unlabelled frames t-1, t, t+1; proposals linked t-1 -> t -> t+1 by link.LINK
         (ICP on the teacher's kept arms, Chamfer gate 4 px; re-linked with the current teacher every --relink steps);
         for proposals linked in all three frames target = mean teacher prob; BCE(student p_t, stopgrad target) where
         |logit p_t - logit target| > eps (hinge); unlinked proposals get no loss. Normalised by the linked proposals
         with target >= 0.1.
  L_eq   two views of one unlabelled frame (build_pseudo nuisance k = 1 + random similarity, build_feats.py --set eq),
         proposals matched by Chamfer <= 3 px after undoing the similarities; symmetric binary KL
         (p_a - p_b)(logit p_a - logit p_b), gradients to both views; normalised by matched pairs with max p >= 0.1.
Batch = 8 labelled + 8 unlabelled triplets + 8 view pairs. AdamW lr 1e-4 (wd 0.01, 100-step warm-up, cosine to 0.03x),
bf16. Every --val_every steps: val F1@8/@4 (478 val crops, tau 0.31, NMS 5) of the EMA (the shipped weights, as in
train.py) and the student; abort if the EMA is below the guardrail at two consecutive checks.

python train_tc.py --name NAME --lam_t 0.3 --lam_e 0.1 [--steps 6000] [--device cuda:0]
"""
import argparse, copy, json, math, sys, time
from multiprocessing import get_context
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import load_h9, ScoreBranch, nms_keep, polylines, val_f1, TAU  # noqa: E402
import link  # noqa: E402

FE = HERE / "feats"
ROOT = Path("$CAMPAIGN")
KEYS = ("f", "ctrl", "anc", "hv", "pt")


def mm(d, extra=()):
    return {k: np.load(FE / d / f"{k}.npy", mmap_mode="r") for k in KEYS + tuple(extra)}


def take(M, idx, dev, keys=KEYS):
    o = {}
    for k in keys:
        a = torch.from_numpy(np.ascontiguousarray(M[k][idx]))
        o[k] = (a.view(torch.int16).view(torch.bfloat16) if k == "f" else a).to(dev, non_blocking=True)
    return o


def cat(*ds):
    return {k: torch.cat([d[k] for d in ds]) for k in KEYS}


@torch.no_grad()
def probs_all(br, M, dev, bs=64):
    out = []
    for b in range(0, len(M["ctrl"]), bs):
        x = take(M, slice(b, b + bs), dev)
        out.append(torch.sigmoid(br.logits(*(x[k] for k in KEYS))).cpu().numpy())
    return np.concatenate(out)


# ------------------------------------------------------------------ unlabelled runs
def unlab_index():
    uids = json.loads((FE / "unlab" / "uids.json").read_text())
    meta = {}
    for d in sorted((HERE / "unlab").iterdir()):
        if (d / "frames.jsonl").exists():
            for l in open(d / "frames.jsonl"):
                r = json.loads(l)
                if r["detected"]:
                    meta[r["uid"]] = (d.name, r["frame"], r["crop"])
    run = [meta[u][0] for u in uids]; fr = np.array([meta[u][1] for u in uids]); crops = [meta[u][2] for u in uids]
    nxt = np.array([i + 1 < len(uids) and run[i + 1] == run[i] and fr[i + 1] == fr[i] + 1 for i in range(len(uids))])
    centers = np.array([i for i in range(1, len(uids) - 1) if nxt[i - 1] and nxt[i]])
    return uids, run, crops, nxt, centers


def _lp(args):
    ca, cb, pa, pb, cra, crb, gate = args
    return link.link_pair(ca, cb, pa, pb, cra, crb, gate)


def relink(pT, U, crops, nxt, gate, nproc=8):
    """Forward links i -> i+1 for every consecutive pair; returns partner_prev, partner_next (Nu,64) and the mean
    Chamfer of the links."""
    Nu = len(pT)
    pairs = np.nonzero(nxt)[0]
    jobs = [(np.asarray(U["ctrl"][i], np.float64), np.asarray(U["ctrl"][i + 1], np.float64), pT[i].astype(np.float64),
             pT[i + 1].astype(np.float64), crops[i], crops[i + 1], gate) for i in pairs]
    with get_context("fork").Pool(nproc) as pool:
        res = pool.map(_lp, jobs, chunksize=16)
    pn = np.full((Nu, 64), -1, np.int16); pp = np.full((Nu, 64), -1, np.int16); chs = []
    for i, (lk, ch) in zip(pairs, res):
        pn[i] = lk
        ok = lk >= 0
        pp[i + 1, lk[ok]] = np.nonzero(ok)[0]
        chs.append(ch)
    return pp, pn, float(np.nanmean(chs)), float(np.mean([(r[0] >= 0).sum() for r in res]))


def _rig(args):
    Aa, Ab, sc = args
    return link.rigid(Aa, Ab, sc)


@torch.no_grad()
def relink_fast(pT, U, crops, nxt, gate, dev, tie=0.5, nproc=8):
    """Same links as relink() (link.link_pair), with the NMS and the 64x64 Chamfer matrices on the GPU (fp32) and only
    the ICP + Hungarian on the CPU."""
    from core import basis_t
    Nu = len(pT)
    ctrl = torch.from_numpy(np.asarray(U["ctrl"])).to(dev).double(); p = torch.from_numpy(pT).to(dev).double()
    keep = torch.cat([nms_keep(ctrl[b:b + 64].float(), p[b:b + 64].float()) for b in range(0, Nu, 64)]).cpu().numpy()
    side = torch.tensor([c["side"] for c in crops], device=dev, dtype=torch.float64)
    lt = torch.tensor([[c["left"], c["top"]] for c in crops], device=dev, dtype=torch.float64)
    q100 = (torch.einsum("pm,nkmc->nkpc", basis_t(100, dev).double(), ctrl) * (side / 512)[:, None, None, None] + lt[:, None, None]).cpu().numpy()
    q32 = torch.einsum("pm,nkmc->nkpc", basis_t(32, dev).double(), ctrl) * (side / 512)[:, None, None, None] + lt[:, None, None]
    pairs = np.nonzero(nxt)[0]
    from common import resample as rs
    arms = [[rs(q100[i, k], 2.0) for k in np.nonzero(keep[i])[0]] for i in range(Nu)]
    jobs = [(arms[i], arms[i + 1], 0.5 * (crops[i]["side"] + crops[i + 1]["side"]) / 512.0) for i in pairs]
    with get_context("fork").Pool(nproc) as pool:
        rts = pool.map(_rig, jobs, chunksize=16)
    pn = np.full((Nu, 64), -1, np.int16); pp = np.full((Nu, 64), -1, np.int16); chs, nls = [], []
    for c0 in range(0, len(pairs), 16):
        pc = pairs[c0:c0 + 16]
        R = torch.from_numpy(np.stack([rts[c0 + j][0] for j in range(len(pc))])).to(dev)
        t = torch.from_numpy(np.stack([rts[c0 + j][1] for j in range(len(pc))])).to(dev)
        qa = torch.einsum("nkpc,ndc->nkpd", q32[pc], R) + t[:, None, None]
        qb = q32[pc + 1]
        D = torch.cdist(qa.reshape(len(pc), -1, 2).float(), qb.reshape(len(pc), -1, 2).float()).reshape(len(pc), 64, 32, 64, 32)
        C = (0.5 * (D.min(4).values.mean(2) + D.min(2).values.mean(3))).double()
        sc = torch.from_numpy(np.array([j[2] for j in jobs[c0:c0 + 16]])).to(dev)
        C = (C / sc[:, None, None]).cpu().numpy()
        for j, i in enumerate(pc):
            r, c = linear_sum_assignment(C[j] + tie * np.abs(pT[i][:, None] - pT[i + 1][None, :]))
            ok = C[j][r, c] <= gate
            pn[i, r[ok]] = c[ok]; pp[i + 1, c[ok]] = r[ok]
            chs.append(C[j][r[ok], c[ok]].mean() if ok.any() else np.nan); nls.append(int(ok.sum()))
    return pp, pn, float(np.nanmean(chs)), float(np.mean(nls))


def _lv(args):
    return np.stack([link.link_views(*a) for a in args])


@torch.no_grad()
def eq_matches(E, V, p_ref, dev, gate=3.0, tie=0.5):
    """Static view matches (geometry frozen; tie-break by H9's probs) = link.link_views, Chamfer on the GPU:
    (Nu, 3 pairs, 64) for view pairs (0,1),(0,2),(1,2)."""
    from core import basis_t
    path = FE / "eq" / "match.npy"
    if path.exists():
        return np.load(path)
    n = len(E["ctrl"]) // V
    PAIRS = [(0, 1), (0, 2), (1, 2)]
    ctrl = torch.from_numpy(np.asarray(E["ctrl"])).to(dev).double()
    T = np.asarray(E["T"], np.float64)
    Ti = np.stack([link.inv_sim(t) for t in T])
    Ti = torch.from_numpy(Ti).to(dev)
    q = torch.einsum("pm,nkmc->nkpc", basis_t(32, dev).double(), ctrl)
    q = torch.einsum("nkpc,ndc->nkpd", q, Ti[:, :, :2]) + Ti[:, None, None, :, 2]
    out = np.full((n, 3, 64), -1, np.int16)
    pr = np.asarray(p_ref, np.float64)
    for c0 in range(0, n, 16):
        idx = np.arange(c0, min(n, c0 + 16))
        for pi, (va, vb) in enumerate(PAIRS):
            ia, ib = idx * V + va, idx * V + vb
            D = torch.cdist(q[ia].reshape(len(idx), -1, 2).float(), q[ib].reshape(len(idx), -1, 2).float()).reshape(len(idx), 64, 32, 64, 32)
            C = (0.5 * (D.min(4).values.mean(2) + D.min(2).values.mean(3))).cpu().numpy()
            for j in range(len(idx)):
                r, c = linear_sum_assignment(C[j] + tie * np.abs(pr[ia[j]][:, None] - pr[ib[j]][None, :]))
                ok = C[j][r, c] <= gate
                out[idx[j], pi, r[ok]] = c[ok]
    np.save(path, out)
    return out


# ------------------------------------------------------------------ losses
def loss_sup(z, L, idx, qtau=4.0, spow=1.0):
    """train.py's score loss (set B) on cached C / G / igc of labelled views."""
    N = z.shape[0]
    C = L["C"][idx].astype(np.float32); G = L["G"][idx]; igc = torch.from_numpy(np.asarray(L["igc"][idx])).to(z.device)
    qt = np.zeros((N, 64), np.float32)
    sk = torch.sigmoid(z.detach()).cpu().numpy()
    for k in range(N):
        g = int(G[k])
        if g == 0:
            continue
        Ck = C[k, :, :g]
        metric = np.exp(-Ck / qtau) * sk[k][:, None] ** spow
        ri, ci = linear_sum_assignment(np.where(Ck <= 8, -metric, 1e6))
        for r_, c_ in zip(ri, ci):
            if Ck[r_, c_] <= 8:
                qt[k, r_] = float(np.exp(-Ck[r_, c_] / qtau))
    qt = torch.from_numpy(qt).to(z.device)
    ps = torch.sigmoid(z)
    qfl = F.binary_cross_entropy_with_logits(z, qt, reduction="none") * (ps - qt).abs() ** 2
    inig = igc & (qt == 0)
    return (qfl * (~inig).float()).sum() / (qt > 0).float().sum().clamp(min=1), qt


def logit(p):
    p = p.clamp(1e-4, 1 - 1e-4)
    return torch.log(p) - torch.log1p(-p)


def loss_tc(z, target, valid, eps):
    zt = logit(target)
    act = valid & ((z - zt).abs() > eps)
    bce = F.binary_cross_entropy_with_logits(z, target, reduction="none")
    ent = F.binary_cross_entropy_with_logits(zt, target, reduction="none")       # constant floor, logged only
    n = (valid & (target >= 0.1)).float().sum().clamp(min=1)
    return (bce * act.float()).sum() / n, ((bce - ent) * act.float()).sum() / n, act.float().sum() / valid.float().sum().clamp(min=1)


def loss_eq(za, zb, m):
    valid = m >= 0
    zbm = torch.gather(zb, 1, m.clamp(min=0).long())
    pa, pb = torch.sigmoid(za), torch.sigmoid(zbm)
    skl = (pa - pb) * (za - zbm)
    n = (valid & (torch.maximum(pa, pb).detach() >= 0.1)).float().sum().clamp(min=1)
    return (skl * valid.float()).sum() / n


# ------------------------------------------------------------------ evaluation helpers
VAL_ROWS = None


H9_VAL_ARMS = 8.433      # H9's mean kept arms per val crop at tau 0.31 (cached path)


@torch.no_grad()
def val_check(br, Vm, dev, tau=TAU, count_match=False):
    """val F1@8/@4 at tau; with count_match also at the val-only re-tuned tau whose mean arm count per val crop equals
    H9's (calibration shift check; no labels used for that tau)."""
    global VAL_ROWS
    if VAL_ROWS is None:
        VAL_ROWS = [json.loads(l) for l in open(ROOT / "data" / "val.jsonl")]
    C, Pp = [], []
    for b in range(0, len(VAL_ROWS), 32):
        x = take(Vm, slice(b, b + 32), dev)
        Pp.append(torch.sigmoid(br.logits(*(x[k] for k in KEYS)))); C.append(x["ctrl"])

    def at(t):
        polys = []
        for c, p in zip(C, Pp):
            polys += polylines(c, nms_keep(c, p, t))
        return polys
    polys = at(tau)
    r = val_f1(polys, VAL_ROWS)
    r["arms_per_crop"] = round(float(np.mean([len(p) for p in polys])), 3)
    if count_match:
        lo, hi = 0.05, 0.6
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            n = sum(int(nms_keep(c, p, mid).sum()) for c, p in zip(C, Pp)) / len(VAL_ROWS)
            lo, hi = (mid, hi) if n > H9_VAL_ARMS else (lo, mid)
        tm = round(0.5 * (lo + hi), 4)
        pm = at(tm); rm = val_f1(pm, VAL_ROWS)
        r["count_matched"] = dict(tau=tm, f1_8=rm[8]["f1"], f1_4=rm[4]["f1"], arms_per_crop=round(float(np.mean([len(p) for p in pm])), 3))
    return r


def volatility(pT, pn, nxt, lo=0.1, hi=0.6):
    """median |dp| of linked proposals with p in [lo, hi] in either frame, and threshold crossings per transition."""
    d, cross, ntr = [], 0, 0
    for i in np.nonzero(nxt)[0]:
        lk = pn[i]; ok = lk >= 0
        a = pT[i][ok]; b = pT[i + 1][lk[ok]]
        sel = ((a >= lo) & (a <= hi)) | ((b >= lo) & (b <= hi))
        d.append(np.abs(a - b)[sel]); cross += int(((a >= TAU) != (b >= TAU)).sum()); ntr += 1
    d = np.concatenate(d)
    return dict(med_dp=round(float(np.median(d)), 4), mean_dp=round(float(np.mean(d)), 4), cross_per_tr=round(cross / max(ntr, 1), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--lam_t", type=float, default=0.3); ap.add_argument("--lam_e", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warm", type=int, default=100); ap.add_argument("--ema", type=float, default=0.999); ap.add_argument("--eps", type=float, default=0.2)
    ap.add_argument("--gate_t", type=float, default=4.0); ap.add_argument("--bl", type=int, default=8); ap.add_argument("--bu", type=int, default=8)
    ap.add_argument("--be", type=int, default=8); ap.add_argument("--val_every", type=int, default=500); ap.add_argument("--relink", type=int, default=1500)
    ap.add_argument("--thr8", type=float, default=0.8168); ap.add_argument("--thr4", type=float, default=0.6322)
    ap.add_argument("--count_match", type=int, default=0, help="1: also check val at the count-matched tau and apply the guardrail there")
    ap.add_argument("--sharpen", type=float, default=1.0, help="EXTENSION (not in the spec): temperature T of a tau-centred sharpening of the temporal target, logit(t') = logit(tau) + (logit(t) - logit(tau)) / T; 1 = spec")
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()
    out = HERE / "runs" / a.name; out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "a")

    def P(*s):
        msg = " ".join(str(x) for x in s); print(msg, flush=True); logf.write(msg + "\n"); logf.flush()
    P("args", json.dumps(vars(a)))
    dev = torch.device(a.device); torch.cuda.set_device(dev)
    rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    net, sd = load_h9("cpu")
    br = ScoreBranch(net.arm).to(dev).train(); del net
    for p in br.parameters():
        p.requires_grad_(True)
    ema = copy.deepcopy(br).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    params = [p for p in br.parameters() if p.requires_grad]
    P("trainable params", sum(p.numel() for p in params))
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    lr_f = lambda s: min(1, (s + 1) / a.warm) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))

    L = mm("lab", ("C", "G", "igc")); U = mm("unlab"); Vm = mm("val")
    uids, run, crops, nxt, centers = unlab_index()
    assert len(uids) == len(U["ctrl"])
    if a.lam_e > 0:
        E = mm("eq", ("T", "src"))
        V = json.loads((FE / "eq" / "meta.json").read_text())["views"]
        EM = eq_matches(E, V, np.load(FE / "eq" / "p_ref.npy", mmap_mode="r"), dev)
        P(f"eq views {len(E['ctrl'])} matched/view-pair {float((EM >= 0).sum(-1).mean()):.1f}")
    else:
        a.be = 0
    P(f"lab {len(L['ctrl'])} unlab {len(uids)} triplets {len(centers)}")
    PAIRS = [(0, 1), (0, 2), (1, 2)]

    hist = []; t0 = time.time(); bad = 0; agg = {}
    pT = probs_all(ema, U, dev)
    lc = FE / "unlab" / f"links_h9_gate{a.gate_t:g}.npz"
    if lc.exists():
        z = np.load(lc); pp, pn, lch, nl = z["pp"], z["pn"], float(z["lch"]), float(z["nl"])
    else:
        pp, pn, lch, nl = relink_fast(pT, U, crops, nxt, a.gate_t, dev)
        np.savez(lc, pp=pp, pn=pn, lch=lch, nl=nl)
    vol0 = volatility(pT, pn, nxt)
    r0 = val_check(ema, Vm, dev)
    P(f"step 0 val EMA {json.dumps(r0)} vol {vol0} link chamfer {lch:.2f} links/pair {nl:.1f} ({time.time() - t0:.0f}s)")
    hist.append(dict(step=0, val_ema=r0, vol=vol0))
    for step in range(1, a.steps + 1):
        for g in opt.param_groups:
            g["lr"] = a.lr * lr_f(step - 1)
        il = np.sort(rng.integers(0, len(L["ctrl"]), a.bl))
        ic = np.sort(rng.choice(centers, a.bu))
        xl = take(L, il, dev); xc = take(U, ic, dev)
        if a.be:
            ie = np.sort(rng.integers(0, len(EM), a.be)); pr = rng.integers(0, 3, a.be)
            va = np.array([i * V + PAIRS[q][0] for i, q in zip(ie, pr)]); vb = np.array([i * V + PAIRS[q][1] for i, q in zip(ie, pr)])
            x = cat(xl, xc, take(E, va, dev), take(E, vb, dev))
        else:
            x = cat(xl, xc)
        with torch.no_grad():
            tri = np.concatenate([ic - 1, ic, ic + 1])
            xt = take(U, tri, dev)
            pt3 = torch.sigmoid(ema.logits(*(xt[k] for k in KEYS))).reshape(3, a.bu, 64)
            ppv = torch.from_numpy(pp[ic].astype(np.int64)).to(dev); pnv = torch.from_numpy(pn[ic].astype(np.int64)).to(dev)
            valid = (ppv >= 0) & (pnv >= 0)
            tgt = (torch.gather(pt3[0], 1, ppv.clamp(min=0)) + pt3[1] + torch.gather(pt3[2], 1, pnv.clamp(min=0))) / 3
            if a.sharpen != 1.0:
                lt = math.log(TAU / (1 - TAU))
                tgt = torch.sigmoid(lt + (logit(tgt) - lt) / a.sharpen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = br(*(x[k] for k in KEYS)).float()
        zl, zc, za, zb = torch.split(z, [a.bl, a.bu, a.be, a.be])
        ls, qt = loss_sup(zl, L, il)
        ltc, ltc_kl, act = loss_tc(zc, tgt, valid, a.eps)
        leq = loss_eq(za, zb, torch.from_numpy(EM[ie, pr].astype(np.int64)).to(dev)) if a.be else torch.zeros((), device=dev)
        loss = ls + a.lam_t * ltc + a.lam_e * leq
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 10.0); opt.step()
        with torch.no_grad():
            for pe, pn_ in zip(ema.parameters(), br.parameters()):
                pe.mul_(a.ema).add_(pn_.detach(), alpha=1 - a.ema)
        for k, v in (("loss", loss), ("sup", ls), ("tc", ltc), ("tc_kl", ltc_kl), ("tc_act", act), ("eq", leq), ("gn", gn),
                     ("linked", valid.float().sum(1).mean())):
            agg.setdefault(k, []).append(float(v))
        if step % 100 == 0:
            P(f"step {step} " + " ".join(f"{k} {np.mean(v):.4f}" for k, v in agg.items()) + f" lr {opt.param_groups[0]['lr']:.2e} {time.time() - t0:.0f}s mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G")
            agg = {}
        if step % a.relink == 0 or step % a.val_every == 0:
            pT = probs_all(ema, U, dev)
            if step % a.relink == 0:
                pn_old = pn
                pp, pn, lch, nl = relink_fast(pT, U, crops, nxt, a.gate_t, dev)
                P(f"relink step {step}: links changed {float((pn != pn_old)[nxt].mean()):.4f} chamfer {lch:.2f} links/pair {nl:.1f}")
        if step % a.val_every == 0 or step == a.steps:
            br.eval()
            r_e = val_check(ema, Vm, dev, count_match=a.count_match); r_s = val_check(br, Vm, dev)
            br.train()
            vol = volatility(pT, pn, nxt)
            torch.save({"ema": ema.state_dict(), "student": br.state_dict(), "step": step, "args": vars(a)}, out / f"step{step:05d}.pt")
            hist.append(dict(step=step, val_ema=r_e, val_student=r_s, vol=vol, link_chamfer=lch, links_per_pair=nl))
            (out / "monitor.json").write_text(json.dumps(hist, indent=1))
            P(f"CHECK step {step} EMA {json.dumps(r_e)} | student {json.dumps(r_s)} | vol {vol} ({time.time() - t0:.0f}s)")
            g8, g4 = (r_e["count_matched"]["f1_8"], r_e["count_matched"]["f1_4"]) if a.count_match else (r_e[8]["f1"], r_e[4]["f1"])
            below = g8 < a.thr8 or g4 < a.thr4
            bad = bad + 1 if below else 0
            if bad >= 2:
                P(f"ABORT: EMA val below guardrail ({a.thr8} / {a.thr4}) at two consecutive checks")
                break
    P("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
