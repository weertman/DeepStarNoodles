#!/usr/bin/env python3
"""EndHead v2: patch-only end refinement trained with PERTURBED end positions (denoising / iterative refinement).

Train-crop maps are memorised by Hydra, so the tracer's own ends on train crops sit close to GT (base error 5 px
vs 8.8 px on val) and a head fitted to them only learns small corrections. Here every training end is moved by a
random offset (along t up to +-16 px, lateral up to +-6 px) before its patch is read (random 24x24 crop of a stored
40x40 local-frame patch at 2 px), and the head predicts the offset of the annotated end from the moved point.
At apply time: it1 = head(centre crop); it2 = head(crop re-centred at it1, quantised to 2 px) + that shift.

    train_end2.py --train data/g0031_g40.pkl [data/g0032_g40.pkl] --val data/val_g40.pkl --name NAME [--q-from runs/H2...]
"""
import argparse, json, pickle, sys, time, zlib
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import heads as H  # noqa

NG, C0, PS = 40, 8, 24     # stored cells, centre-crop start, crop size


def crop(P, bi, i, j):
    """P (N,21,40,40) tensor; bi (B,) rows; i, j (B,) cell offsets in [-8, 8] -> (B,21,24,24)."""
    ar = torch.arange(PS, device=P.device)
    R = (C0 + i)[:, None] + ar[None]; Cc = (C0 + j)[:, None] + ar[None]
    x = P[bi[:, None, None], :, R[:, :, None], Cc[:, None, :]]          # (B,24,24,21)
    return x.permute(0, 3, 1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True); ap.add_argument("--val", default="data/val_g40.pkl")
    ap.add_argument("--name", required=True); ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--ds", type=int, default=8, help="max |offset| along t in cells (2 px)")
    ap.add_argument("--dn", type=int, default=3, help="max |offset| lateral in cells")
    ap.add_argument("--p0", type=float, default=0.25, help="share of unperturbed rows")
    ap.add_argument("--tol", type=float, default=10.0); ap.add_argument("--clip", type=float, default=24.0)
    ap.add_argument("--q-from", default="runs/H2_g3132_nohid_flip"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", default=None)
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); dev = "cuda"
    out = HERE / "runs" / a.name; out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    excl = set()
    if a.exclude:
        sys.path.insert(0, str(HERE.parent.parent)); import hc; excl = {r["uid"] for r in hc.rows(a.exclude)}
    Pb, Pt, Tb, Tt, U = [], [], [], [], []
    for p in a.train:
        D = pickle.load(open(HERE / p, "rb")); A = D["A"]
        uid = np.array([D["crops"][k]["uid"] for k in A["crop"]])
        m = (A["mc"] <= a.tol) & ~np.isin(uid, list(excl))
        Pb.append(torch.from_numpy(A["patch"]["base"][m])); Pt.append(torch.from_numpy(A["patch"]["tip"][m]))
        Tb.append(A["tgt"]["base"][m]); Tt.append(A["tgt"]["tip"][m]); U.append(uid[m]); del D, A
    P = {"base": torch.cat(Pb), "tip": torch.cat(Pt)}; del Pb, Pt          # CPU; batches are copied to the GPU
    T = {"base": torch.as_tensor(np.concatenate(Tb), device=dev), "tip": torch.as_tensor(np.concatenate(Tt), device=dev)}
    U = np.concatenate(U); hold = np.array([zlib.crc32(u.encode()) % 10 == 0 for u in U]); tr = np.nonzero(~hold)[0]; ho = np.nonzero(hold)[0]
    print(f"rows {len(U)} (train {len(tr)}, hold {len(ho)}), patches {P['base'].shape} {time.time() - t0:.0f}s", flush=True)
    models = {e: H.EndHead(n_scalar=0, use_hidden=False).to(dev) for e in ("base", "tip")}
    params = [p for m in models.values() for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(tr) // a.bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    z0 = lambda n: torch.zeros(n, 0, device=dev)

    def batch_loss(e, bi, train):
        B = len(bi); bi_t = torch.as_tensor(bi, device=dev)
        if train:
            i = torch.randint(-a.ds, a.ds + 1, (B,), device=dev); j = torch.randint(-a.dn, a.dn + 1, (B,), device=dev)
            z = torch.rand(B, device=dev) < a.p0; i = torch.where(z, 0, i); j = torch.where(z, 0, j)
        else:
            g = torch.Generator(device="cpu").manual_seed(int(bi[0]))
            i = torch.randint(-a.ds, a.ds + 1, (B,), generator=g).to(dev); j = torch.randint(-a.dn, a.dn + 1, (B,), generator=g).to(dev)
        x = crop(P[e][torch.as_tensor(bi)].to(dev, non_blocking=True), torch.arange(B, device=dev), i, j); y = T[e][bi_t] - 2.0 * torch.stack([i, j], 1).float()
        if train:
            f = torch.rand(B, device=dev) < 0.5
            x = torch.where(f[:, None, None, None], x.flip(-1), x); y = y * torch.stack([torch.ones(B, device=dev), 1 - 2 * f.float()], 1)
        y = y.clamp(-a.clip, a.clip)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = models[e](x, None, z0(B)).float()
        return F.smooth_l1_loss(o, y, beta=2.0)

    st = 0
    for ep in range(a.epochs):
        for m in models.values(): m.train()
        perm = rng.permutation(tr); tot = np.zeros(2); nb = 0
        for k in range(0, len(perm) - a.bs + 1, a.bs):
            bi = perm[k:k + a.bs]
            lb = batch_loss("base", bi, True); lt = batch_loss("tip", bi, True)
            opt.zero_grad(set_to_none=True); (lb + lt).backward(); nn.utils.clip_grad_norm_(params, 5.0); opt.step()
            if st < steps: sched.step(); st += 1
            tot += [lb.item(), lt.item()]; nb += 1
        for m in models.values(): m.eval()
        with torch.no_grad():
            hl = np.mean([[batch_loss(e, ho[k:k + 2048], False).item() for e in ("base", "tip")] for k in range(0, len(ho), 2048)], 0)
        print(f"ep {ep} train base {tot[0]/nb:.3f} tip {tot[1]/nb:.3f} | hold(perturbed) base {hl[0]:.3f} tip {hl[1]:.3f} | {time.time() - t0:.0f}s", flush=True)
    torch.save({e: m.state_dict() for e, m in models.items()} | {"args": vars(a)}, out / "end2.pt")
    del P, T; torch.cuda.empty_cache()
    # ---- apply to val (and nothing else): iteration 1 (centre crop), iteration 2 (re-centred crop)
    D = pickle.load(open(HERE / a.val, "rb")); A = D["A"]; N = len(A["mc"])
    res, info = {}, {}
    with torch.no_grad():
        for e in ("base", "tip"):
            Pv = torch.from_numpy(A["patch"][e]).to(dev); its = []
            shift = torch.zeros(N, 2, device=dev); pred = torch.zeros(N, 2, device=dev)
            for it in range(3):
                outp = []
                for k in range(0, N, 2048):
                    bi = torch.arange(k, min(N, k + 2048), device=dev)
                    si = (shift[bi] / 2).round().long()
                    x = crop(Pv, bi, si[:, 0].clamp(-8, 8), si[:, 1].clamp(-8, 8))
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        outp.append(models[e](x, None, z0(len(bi))).float())
                o = torch.cat(outp); qs = 2.0 * (shift / 2).round().clamp(-8, 8)
                pred = qs + o; its.append(pred.cpu().numpy()); shift = pred
            res[e] = its; del Pv
    m8 = A["mc"] <= 8
    for e in ("base", "tip"):
        tg = A["tgt"][e][m8]
        info[e] = dict(before=float(np.linalg.norm(tg, axis=1).mean()), **{f"it{k+1}": float(np.linalg.norm(tg - res[e][k][m8], axis=1).mean()) for k in range(3)},
                       med_before=float(np.median(np.linalg.norm(tg, axis=1))), **{f"med_it{k+1}": float(np.median(np.linalg.norm(tg - res[e][k][m8], axis=1))) for k in range(3)})
        print(e, json.dumps({k: round(v, 3) for k, v in info[e].items()}), flush=True)
    qv = dict(np.load(HERE / a.q_from / "pred_val.npz"))["q"]
    for k in range(3):
        d = HERE / "runs" / f"{a.name}_it{k+1}"; d.mkdir(exist_ok=True)
        np.savez(d / "pred_val.npz", base=res["base"][k], tip=res["tip"][k], q=qv)
    json.dump(dict(args=vars(a), val=info), open(out / "info.json", "w"), indent=1)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
