#!/usr/bin/env python3
"""Dihedral test-time augmentation of a Hydra: cache {x, raw} like eval_tracer.build_cache, but raw geometry logits
(channels 0-9) are the mean over transforms of the de-transformed logits; embedding channels (10-17) come from the
identity pass only (instance embeddings are not equivariant). dx (ch 2) / dy (ch 3) are tanh logits of the arm
direction: x-flip negates dx, y-flip negates dy, transpose swaps them.
    tta_cache.py --hydra MODELS/hydra.pt --split val --out DIR --group d4|flip4 [--also-flip4 DIR2]
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
B = Path("$CAMPAIGN")
sys.path.insert(0, str(B / "core_snapshot")); sys.path.insert(0, str(B / "ours_hc"))
import hc
from deepstarnoodles.hydra import HydraPredictor, HydraInferConfig

def op(t, k, field):
    """k in 'x','y','t'; t is (B,C,H,W); involution."""
    if k == "x":
        t = t.flip(-1)
        if field: t = t.clone(); t[:, 2] = -t[:, 2]
    elif k == "y":
        t = t.flip(-2)
        if field: t = t.clone(); t[:, 3] = -t[:, 3]
    else:
        t = t.transpose(-1, -2)
        if field: t = t[:, [0, 1, 3, 2] + list(range(4, t.shape[1]))]
    return t.contiguous()

def shift(t, dy, dx):
    """content moves by (dy, dx) px; borders replicate-padded."""
    if dy == 0 and dx == 0: return t
    H, W = t.shape[-2:]; p = max(abs(dy), abs(dx))
    tp = torch.nn.functional.pad(t, (p, p, p, p), mode="replicate")
    return tp[..., p - dy:p - dy + H, p - dx:p - dx + W].contiguous()

D4 = [(), ("x",), ("y",), ("x", "y"), ("t",), ("t", "x"), ("t", "y"), ("t", "x", "y")]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hydra", default="$DSN_REPO/MODELS/hydra.pt")
    ap.add_argument("--split", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--out-flip4", default=None); ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--scales", default="1.0", help="comma list; each scale runs all of D4 at round(512*s/32)*32 px")
    ap.add_argument("--out-scale-only", default=None, help="also write the mean over the non-1.0 scales only")
    ap.add_argument("--shifts", default="0:0", help="comma list of dy:dx pixel shifts (at 512 px); each runs all of D4")
    a = ap.parse_args()
    rows = hc.rows(a.split)[: a.limit]; root = hc.SPLITS[a.split][0].parent
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    o4 = Path(a.out_flip4) if a.out_flip4 else None
    if o4: o4.mkdir(parents=True, exist_ok=True)
    scales = [float(v) for v in a.scales.split(",")]
    shifts = [tuple(int(t) for t in v.split(":")) for v in a.shifts.split(",")]
    os_ = Path(a.out_scale_only) if a.out_scale_only else None
    if os_: os_.mkdir(parents=True, exist_ok=True)
    hydra = HydraPredictor(Path(a.hydra), HydraInferConfig(device="cuda"))
    todo = [r for r in rows if not (out / f"{r['uid']}.pt").is_file()]
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(todo), a.batch):
            b = todo[i:i + a.batch]
            x = hydra.preprocess_batch([np.asarray(Image.open(root / r["image"]).convert("RGB")) for r in b]).to(hydra.device)
            outs, souts = [], []
            for sc in scales:
                S = int(round(512 * sc / 32) * 32)
                x0 = x if S == 512 else torch.nn.functional.interpolate(x, size=(S, S), mode="bilinear", align_corners=False, antialias=S < 512)
                for (dy, dx) in shifts:
                  xs = shift(x0, dy, dx)
                  for ops in D4:
                    xi = xs
                    for k in ops: xi = op(xi, k, False)
                    raw, _ = hydra.predict_tensor_batch(xi)
                    raw = raw.float()
                    for k in reversed(ops): raw = op(raw, k, True)
                    raw = shift(raw, -dy, -dx)
                    if S != 512: raw = torch.nn.functional.interpolate(raw, size=(512, 512), mode="bilinear", align_corners=False, antialias=S > 512)
                    (outs if S == 512 else souts).append(raw)
            ident = outs[0] if outs else souts[0]
            allo = outs + souts
            g8 = torch.stack([o[:, :10] for o in allo]).mean(0)
            g4 = torch.stack([o[:, :10] for o in outs[:4]]).mean(0) if o4 else None
            gs = torch.stack([o[:, :10] for o in souts]).mean(0) if os_ else None
            for kk, r in enumerate(b):
                for dst, g in ((out, g8), (o4, g4), (os_, gs)):
                    if dst is None: continue
                    rawk = torch.cat([g[kk], ident[kk, 10:]], 0).cpu()
                    tmp = dst / f"{r['uid']}.pt.tmp"
                    torch.save({"x": x[kk].half().cpu(), "raw": rawk}, tmp); tmp.rename(dst / f"{r['uid']}.pt")
            if i % 200 == 0: print(f"{a.split} {i}/{len(todo)} {time.time()-t0:.0f}s", flush=True)
    print(f"done {a.split} {len(todo)} in {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
