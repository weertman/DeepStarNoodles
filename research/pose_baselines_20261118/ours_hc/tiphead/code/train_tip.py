#!/usr/bin/env python3
"""Train a tip keypoint head on the frozen published Hydra trunk (train split only; val only for reporting /
epoch selection). Writes runs/<name>/{config.json, log.jsonl, head_eXX.pt (EMA), val_eXX.npz? (no)}.

  CUDA_VISIBLE_DEVICES=0 taskset -c 36-47 $PY train_tip.py --name s4_focal_s4 --mode s4 --loss focal --sigma 4
"""
import argparse, copy, json, sys, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tiplib, evalpts  # noqa: E402
B = tiplib.B
T = B / "ours_hc/tiphead"


def val_features(trunk, device):
    """FPN features of the 478 val crops from the stage-1 cache inputs (exactly what the tracer's maps came from)."""
    f = T / "cache/val_fpn.pt"
    if f.is_file(): return torch.load(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    uids = [r["uid"] for r in evalpts.kp.ROWS]; feats = []
    for i in range(0, len(uids), 16):
        x = torch.stack([torch.load(B / f"ours_hc/cache_val/{u}.pt")["x"] for u in uids[i:i + 16]]).to(device).float()
        feats.append(tiplib.trunk_features(trunk, x).half().cpu())
    d = dict(uids=uids, feat=torch.cat(feats)); torch.save(d, f); return d


@torch.no_grad()
def run_head(head, VF, device, bs=32):
    out = {}
    for i in range(0, len(VF["uids"]), bs):
        y = head(VF["feat"][i:i + bs].to(device).float()).float().cpu().numpy()
        for k, u in enumerate(VF["uids"][i:i + bs]): out[u] = y[k]
    return out


def evaluate(head, VF, device, mode, nms_px):
    y = run_head(head, VF, device)
    pred = {u: tiplib.decode(v, mode, thr=0.02, nms_px=nms_px) for u, v in y.items()}
    return evalpts.full_report(pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--mode", default="s4", choices=["s4", "full"])
    ap.add_argument("--loss", default="focal", choices=["focal", "mse"]); ap.add_argument("--sigma", type=float, default=4.0)
    ap.add_argument("--alpha", type=float, default=2.0); ap.add_argument("--beta", type=float, default=4.0)
    ap.add_argument("--neg-weight", type=float, default=1.0); ap.add_argument("--off-weight", type=float, default=1.0)
    ap.add_argument("--peak-weight", type=float, default=20.0)
    ap.add_argument("--w-short", type=float, default=1.0); ap.add_argument("--short-len", type=float, default=80.0)
    ap.add_argument("--w-crowd", type=float, default=1.0); ap.add_argument("--crowd-px", type=float, default=20.0)
    ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100); ap.add_argument("--final-factor", type=float, default=0.05)
    ap.add_argument("--ema", type=float, default=0.998); ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261125); ap.add_argument("--nms-px", type=float, default=0.0)
    ap.add_argument("--init", default="endpoint", choices=["endpoint", "fresh"])
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    import random; random.seed(a.seed)
    torch.set_num_threads(4)
    dev = "cuda"
    out = T / "runs" / a.name; out.mkdir(parents=True, exist_ok=True)
    cfg = dict(mode=a.mode, loss=a.loss, sigma=a.sigma, alpha=a.alpha, beta=a.beta, neg_weight=a.neg_weight,
               off_weight=a.off_weight, peak_weight=a.peak_weight, w_short=a.w_short, short_len=a.short_len,
               w_crowd=a.w_crowd, crowd_px=a.crowd_px)
    json.dump(dict(vars(a), loss_cfg=cfg, train=str(B / "data/train.jsonl"), trunk=str(tiplib.HYDRA)), open(out / "config.json", "w"), indent=1)
    trunk = tiplib.load_trunk(dev)
    head = tiplib.TipHead(a.mode).to(dev)
    if a.init == "endpoint": head.init_from_endpoint(trunk.endpoint_head)
    ema = copy.deepcopy(head).eval()
    for p in ema.parameters(): p.requires_grad_(False)
    VF = val_features(trunk, dev)
    log = open(out / "log.jsonl", "a")
    rep = evaluate(ema, VF, dev, a.mode, a.nms_px); print(evalpts.line(rep, "e00"), flush=True)
    log.write(json.dumps(dict(epoch=0, val=rep)) + "\n"); log.flush()
    ds = tiplib.TipDS(B / "data/train.jsonl", augment=True)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                                     persistent_workers=True, pin_memory=True, prefetch_factor=4)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.wd)
    total = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) *
                                              (a.final_factor + (1 - a.final_factor) * 0.5 * (1 + np.cos(np.pi * min(s, total) / total))))
    step = 0
    for ep in range(1, a.epochs + 1):
        head.train(); t0 = time.time(); acc = {}
        for batch in dl:
            batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
            feat = tiplib.trunk_features(trunk, batch["image"])
            loss, parts = tiplib.tip_loss(head(feat), batch, cfg)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0); opt.step(); sched.step(); step += 1
            with torch.no_grad():
                for pe, ph in zip(ema.parameters(), head.parameters()): pe.mul_(a.ema).add_(ph.detach(), alpha=1 - a.ema)
                for be, bh in zip(ema.buffers(), head.buffers()): be.copy_(bh)
            for k, v in parts.items(): acc[k] = acc.get(k, 0.0) + v
            if step % 50 == 0:
                print(f"ep {ep} step {step}/{total} " + " ".join(f"{k} {v / 50:.4f}" for k, v in acc.items()) +
                      f" {time.time() - t0:.0f}s", flush=True); acc = {}
        torch.save(dict(head=ema.state_dict(), mode=a.mode, epoch=ep, cfg=cfg), out / f"head_e{ep:02d}.pt")
        rep = evaluate(ema, VF, dev, a.mode, a.nms_px)
        print(evalpts.line(rep, f"e{ep:02d}") + f" | epoch {time.time() - t0:.0f}s", flush=True)
        log.write(json.dumps(dict(epoch=ep, step=step, epoch_s=round(time.time() - t0, 1), val=rep)) + "\n"); log.flush()


if __name__ == "__main__":
    main()
