#!/usr/bin/env python3
"""Train EndHead (base, tip) and QualHead on collected TRAIN candidates; predict val + train1000 candidates.

    train_heads.py --train data/g0031.pkl [--exclude train1000] --name NAME [--epochs 12] [--no-hidden] [--no-patch]
Writes runs/NAME/{heads.pt, pred_val.npz, pred_train1000.npz, info.json}. Val is only predicted (diagnostics printed).
"""
import argparse, json, pickle, sys, time, zlib
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = Path(__file__).resolve().parent; S2 = HERE.parent
for p in (S2.parent.parent / "core_snapshot", S2.parent, S2, HERE):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
from s1fit import feats, endfix, fitting  # noqa
import heads as H  # noqa

COLS = [i for i, n in enumerate(feats.FAST_NAMES) if n not in fitting.GRU_COLS]


def scalars(D):
    """Per-arm, per-end scalars from the crop's full WIDE candidate set (same at train and apply time)."""
    out = {"base": [], "tip": []}
    for c in D["crops"]:
        arms = c["arms"]
        if not arms: continue
        polys = [np.asarray(a["polyline"], np.float64) for a in arms]
        bases = np.array([p[0] for p in polys]); disc = np.median(bases, 0)
        for e in ("base", "tip"):
            ps, fr = zip(*[(p[::(1 if e == "base" else -1)], None) for p in polys])
            rows = []
            rr = np.array([np.linalg.norm(p[0] - disc) for p in ps]); medr = np.median(np.linalg.norm(bases - disc, axis=1))
            for a, p, r in zip(arms, ps, rr):
                t, n, cum = endfix._frame(p); rad = p[0] - disc; rn = np.linalg.norm(rad) + 1e-9
                rows.append([cum[-1], len(p), a["steps"], a["tip_score"], a["base_score"], a["state_confidence"], len(arms),
                             r, r - medr, medr, float(rad @ -t) / rn, float(rad @ n) / rn])
            out[e].append(np.asarray(rows, np.float32))
    return {e: np.concatenate(v) for e, v in out.items()}


def unique_labels(D, tol=8.0):
    """1 if the candidate is the one the paper matcher (greedy one-to-one, closest first) assigns to a GT at tol."""
    out = []
    for c in D["crops"]:
        n = c["n"]
        if not n: continue
        y = np.zeros(n, np.float32); C = c["C"]
        if C.size:
            order = np.argsort(C, axis=None, kind="stable"); ud, ug = set(), set()
            for f in order:
                i, j = divmod(int(f), C.shape[1])
                if C[i, j] > tol: break
                if i in ud or j in ug: continue
                ud.add(i); ug.add(j); y[i] = 1
        out.append(y)
    return np.concatenate(out)


def arm_X(D):
    return np.nan_to_num(np.concatenate([c["X"][:, COLS] for c in D["crops"] if c["n"]]), nan=0, posinf=99, neginf=-99).astype(np.float32)


def tens(D, dev):
    A = D["A"]
    return dict(hid=torch.as_tensor(A["hid"]).to(dev), pst=torch.as_tensor(A["pst"]).to(dev),
                pb=torch.as_tensor(A["patch"]["base"]).to(dev), pt=torch.as_tensor(A["patch"]["tip"]).to(dev),
                X=torch.as_tensor(arm_X(D)).to(dev), sc={e: torch.as_tensor(v).to(dev) for e, v in scalars(D).items()})


def predict(models, T, bs=2048):
    eb, et, q = models
    out = {k: [] for k in ("base", "tip", "q")}
    for m in models: m.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(T["hid"]), bs):
            s = slice(i, i + bs); g = lambda v: v[s].to("cuda")
            out["base"].append(eb(g(T["pb"]), g(T["hid"])[:, 1], g(T["sc"]["base"])).float())
            out["tip"].append(et(g(T["pt"]), g(T["hid"])[:, 0], g(T["sc"]["tip"])).float())
            out["q"].append(q(g(T["X"]), g(T["pst"]), g(T["hid"]), g(T["pb"]), g(T["pt"])).float())
    return {k: torch.cat(v).cpu().numpy() for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True); ap.add_argument("--exclude", default=None)
    ap.add_argument("--name", required=True); ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--no-hidden", action="store_true"); ap.add_argument("--no-patch", action="store_true")
    ap.add_argument("--end-tol", type=float, default=10.0); ap.add_argument("--clip", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--flip", action="store_true")
    ap.add_argument("--pred", nargs="+", default=["val", "train1000"], help="data/<name>.pkl sets to predict")
    ap.add_argument("--wd", type=float, default=1e-4); ap.add_argument("--unique", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); dev = "cuda"
    out = HERE / "runs" / a.name; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    Ds = [pickle.load(open(HERE / p if not p.startswith("/") else p, "rb")) for p in a.train]
    excl = set()
    if a.exclude:
        import hc; excl = {r["uid"] for r in hc.rows(a.exclude)}
    Ts, keep_rows, ys = [], [], []
    for D in Ds:
        T = tens(D, "cpu"); A = D["A"]
        uid = np.array([D["crops"][k]["uid"] for k in A["crop"]])
        Ts.append(T); keep_rows.append(~np.isin(uid, list(excl)))
        ys.append(dict(mc=A["mc"], tb=A["tgt"]["base"], tt=A["tgt"]["tip"], uid=uid, un=unique_labels(D)))
    cat = lambda k: torch.cat([T[k] for T in Ts]) if k != "sc" else {e: torch.cat([T["sc"][e] for T in Ts]) for e in ("base", "tip")}
    T = {k: cat(k) for k in ("hid", "pst", "pb", "pt", "X", "sc")}
    keep = np.concatenate(keep_rows); mc = np.concatenate([y["mc"] for y in ys]); uid = np.concatenate([y["uid"] for y in ys])
    tb = np.concatenate([y["tb"] for y in ys]); tt = np.concatenate([y["tt"] for y in ys])
    hold = np.array([zlib.crc32(u.encode()) % 10 == 0 for u in uid])
    tr = keep & ~hold; ho = keep & hold
    print(f"loaded {len(mc)} arms ({keep.sum()} kept after exclude, train {tr.sum()}, hold {ho.sum()}) in {time.time() - t0:.0f}s", flush=True)
    uh, up = not a.no_hidden, not a.no_patch
    eb, et = H.EndHead(use_hidden=uh, use_patch=up).to(dev), H.EndHead(use_hidden=uh, use_patch=up).to(dev)
    q = H.QualHead(len(COLS), use_hidden=uh, use_patch=up, n_out=3 if a.unique else 2).to(dev)
    for m, e in ((eb, "base"), (et, "tip")):
        mu, sd = H.robust_stats(T["sc"][e][torch.as_tensor(tr)].cpu().numpy()); m.sc_mu.copy_(torch.as_tensor(mu)); m.sc_sd.copy_(torch.as_tensor(sd))
    mu, sd = H.robust_stats(T["X"][torch.as_tensor(tr)].cpu().numpy()); q.x_mu.copy_(torch.as_tensor(mu)); q.x_sd.copy_(torch.as_tensor(sd))
    un = np.concatenate([y["un"] for y in ys])
    Yq = torch.as_tensor(np.stack([mc <= 8, mc <= 4] + ([un > 0] if a.unique else []), 1).astype(np.float32), device=dev)
    Yb = torch.as_tensor(np.clip(tb, -a.clip, a.clip), device=dev); Yt = torch.as_tensor(np.clip(tt, -a.clip, a.clip), device=dev)
    endmask = torch.as_tensor(mc <= a.end_tol, device=dev)
    params = list(eb.parameters()) + list(et.parameters()) + list(q.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    idx_tr = np.nonzero(tr)[0]; steps = a.epochs * (len(idx_tr) // a.bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    def losses(ix):
        ix_c = torch.as_tensor(ix); ix_t = ix_c.to(dev)
        h, pb, pt = T["hid"][ix_c].to(dev), T["pb"][ix_c].to(dev), T["pt"][ix_c].to(dev)
        yb, yt = Yb[ix_t], Yt[ix_t]
        if a.flip and eb.training:   # lateral mirror: patch cols reversed, lateral target negated (no hidden state)
            f = torch.rand(len(ix_t), device=dev) < 0.5
            pb = torch.where(f[:, None, None, None], pb.flip(-1), pb); pt = torch.where(f[:, None, None, None], pt.flip(-1), pt)
            sgn = torch.stack([torch.ones_like(f, dtype=torch.float32), 1 - 2 * f.float()], 1); yb, yt = yb * sgn, yt * sgn
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ob = eb(pb, h[:, 1], T["sc"]["base"][ix_c].to(dev)).float(); ot = et(pt, h[:, 0], T["sc"]["tip"][ix_c].to(dev)).float()
            oq = q(T["X"][ix_c].to(dev), T["pst"][ix_c].to(dev), h, pb, pt).float()
        m = endmask[ix_t].float()[:, None]
        lb = (F.smooth_l1_loss(ob, yb, beta=2.0, reduction="none") * m).sum() / m.sum().clamp_min(1) / 2
        lt = (F.smooth_l1_loss(ot, yt, beta=2.0, reduction="none") * m).sum() / m.sum().clamp_min(1) / 2
        lq = F.binary_cross_entropy_with_logits(oq, Yq[ix_t])
        return lb, lt, lq
    st = 0
    for ep in range(a.epochs):
        for m in (eb, et, q): m.train()
        perm = np.random.permutation(idx_tr); tot = np.zeros(3); nb = 0
        for i in range(0, len(perm) - a.bs + 1, a.bs):
            lb, lt, lq = losses(perm[i:i + a.bs]); loss = lb + lt + 3 * lq
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(params, 5.0); opt.step()
            if st < steps: sched.step(); st += 1
            tot += [lb.item(), lt.item(), lq.item()]; nb += 1
        for m in (eb, et, q): m.eval()
        with torch.no_grad():
            hl = np.mean([[x.item() for x in losses(np.nonzero(ho)[0][j:j + 2048])] for j in range(0, ho.sum(), 2048)], 0)
        print(f"ep {ep} train base {tot[0]/nb:.3f} tip {tot[1]/nb:.3f} q {tot[2]/nb:.4f} | hold base {hl[0]:.3f} tip {hl[1]:.3f} q {hl[2]:.4f} "
              f"| {time.time() - t0:.0f}s", flush=True)
    torch.save(dict(eb=eb.state_dict(), et=et.state_dict(), q=q.state_dict(), args=vars(a)), out / "heads.pt")
    del T, Ts; torch.cuda.empty_cache()
    info = dict(args=vars(a), n_train=int(tr.sum()), n_hold=int(ho.sum()))
    for split in a.pred:
        D = pickle.load(open(HERE / f"data/{split}.pkl", "rb")); Tv = tens(D, "cpu")
        P = predict((eb, et, q), Tv); np.savez(out / f"pred_{split}.npz", **P)
        A = D["A"]; m8 = A["mc"] <= 8
        r = {}
        for e in ("base", "tip"):
            tg = A["tgt"][e][m8]; pr = P[e][m8]
            r[f"{e}_err_before"] = float(np.linalg.norm(tg, axis=1).mean()); r[f"{e}_err_after"] = float(np.linalg.norm(tg - pr, axis=1).mean())
            r[f"{e}_med_before"] = float(np.median(np.linalg.norm(tg, axis=1))); r[f"{e}_med_after"] = float(np.median(np.linalg.norm(tg - pr, axis=1)))
        from sklearn.metrics import roc_auc_score
        r["auc8"] = float(roc_auc_score(A["mc"] <= 8, P["q"][:, 0])); r["auc4"] = float(roc_auc_score(A["mc"] <= 4, P["q"][:, 1]))
        if P["q"].shape[1] > 2: r["aucU"] = float(roc_auc_score(unique_labels(D) > 0, P["q"][:, 2]))
        info[split] = r; print(split, json.dumps({k: round(v, 4) for k, v in r.items()}), flush=True)
        del Tv
    json.dump(info, open(out / "info.json", "w"), indent=1)
    print(f"done {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
