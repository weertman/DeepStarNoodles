#!/usr/bin/env python3
"""Convert arms_raw polylines into YOLO-seg instance polygons (one instance per arm).

Each arm becomes a band around its polyline. Half-width at arc length s:
    hw(s) = clip(k * Lref, hw_min, hw_max) * (1 - (1 - taper) * s / L)
Lref = median arm length of the crop (animal size proxy) or, with --fixed-hw, a constant.
With --own-frac f the base half-width of each arm is further capped at f x its own length (short arms get thin bands).
Pixels claimed by several arms go to the arm whose centreline is nearest relative to its local half-width,
so bands are clipped where arms meet at the disc.

    python convert.py --data /workspace/pb/data --out /workspace/pb/methods/armseg/datasets/rel09 --k 0.09 --taper 0.4
"""
import argparse, json, os
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import cv2


def densify(p, step=1.0):
    p = np.asarray(p, np.float64)
    if len(p) < 2:
        return p, np.zeros(len(p))
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    L = s[-1]
    if L <= 0:
        return p[:1], np.zeros(1)
    t = np.arange(0, L + 1e-6, step)
    if t[-1] < L:
        t = np.append(t, L)
    x = np.interp(t, s, p[:, 0]); y = np.interp(t, s, p[:, 1])
    return np.stack([x, y], 1), t


def arm_masks(arms, H=512, W=512, k=0.09, taper=0.4, hw_min=2.0, hw_max=22.0, fixed_hw=None, own_frac=0.0):
    dens = [densify(a) for a in arms]
    lens = [t[-1] if len(t) else 0 for _, t in dens]
    lref = float(np.median(lens)) if lens else 0
    base_hw = fixed_hw if fixed_hw else float(np.clip(k * lref, hw_min, hw_max))
    n = len(arms)
    best = np.full((H, W), np.inf, np.float32)   # normalized distance d / hw
    owner = np.full((H, W), -1, np.int32)
    yy, xx = np.mgrid[0:H, 0:W]
    for i, (p, t) in enumerate(dens):
        if len(p) == 0:
            continue
        L = max(t[-1], 1e-6)
        b = min(base_hw, max(own_frac * L, hw_min)) if own_frac > 0 else base_hw   # thinner bands for short arms
        hw = b * (1 - (1 - taper) * t / L)
        hw = np.maximum(hw, hw_min if not fixed_hw else 1.0)
        # bounding box to restrict computation
        r = hw.max() + 2
        x0 = int(max(0, np.floor(p[:, 0].min() - r))); x1 = int(min(W, np.ceil(p[:, 0].max() + r)))
        y0 = int(max(0, np.floor(p[:, 1].min() - r))); y1 = int(min(H, np.ceil(p[:, 1].max() + r)))
        if x1 <= x0 or y1 <= y0:
            continue
        px = xx[y0:y1, x0:x1].reshape(-1, 1).astype(np.float32); py = yy[y0:y1, x0:x1].reshape(-1, 1).astype(np.float32)
        # chunk over centreline points to bound memory
        nd = np.full(px.shape[0], np.inf, np.float32)
        for c in range(0, len(p), 256):
            q = p[c:c + 256].astype(np.float32); h = hw[c:c + 256].astype(np.float32)
            d = np.sqrt((px - q[None, :, 0]) ** 2 + (py - q[None, :, 1]) ** 2) / h[None]
            nd = np.minimum(nd, d.min(1))
        nd = nd.reshape(y1 - y0, x1 - x0)
        sub_b = best[y0:y1, x0:x1]; sub_o = owner[y0:y1, x0:x1]
        upd = (nd <= 1.0) & (nd < sub_b)
        sub_b[upd] = nd[upd]; sub_o[upd] = i
    return owner, base_hw


def mask_to_polygon(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 0.6, True).reshape(-1, 2)
    if len(c) < 3:
        return None
    return c


ARGS = None


def one(args):
    split, j, r = args
    a = ARGS; data = Path(a.data); out = Path(a.out).resolve()
    src = (data / r["image"]).resolve()
    dst = out / "images" / split / src.name
    if not dst.exists():
        os.symlink(src, dst)
    owner, bhw = arm_masks(r["arms_raw"], k=a.k, taper=a.taper, hw_min=a.hw_min, hw_max=a.hw_max, fixed_hw=a.fixed_hw,
                           own_frac=a.own_frac)
    lines = []
    for i in range(len(r["arms_raw"])):
        poly = mask_to_polygon(owner == i)
        if poly is None:
            continue
        lines.append("0 " + " ".join(f"{x / 512:.5f} {y / 512:.5f}" for x, y in poly))
    (out / "labels" / split / (src.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
    if a.preview and split == "train" and j < a.preview:
        img = cv2.imread(str(src))
        col = np.random.default_rng(0).integers(60, 255, (len(r["arms_raw"]) + 1, 3))
        ov = img.copy()
        for i in range(len(r["arms_raw"])):
            ov[owner == i] = col[i]
        cv2.imwrite(str(out / f"preview_{j}.png"), cv2.addWeighted(img, 0.5, ov, 0.5, 0))
    return bhw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/workspace/pb/data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=float, default=0.09)
    ap.add_argument("--taper", type=float, default=0.4)
    ap.add_argument("--hw-min", type=float, default=2.0)
    ap.add_argument("--hw-max", type=float, default=22.0)
    ap.add_argument("--fixed-hw", type=float, default=None)
    ap.add_argument("--own-frac", type=float, default=0.0,
                    help="cap each arm's base half-width at own_frac x its own length (0 = off)")
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--preview", type=int, default=0, help="write N preview overlays")
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    data = Path(a.data); out = Path(a.out).resolve()
    stats = []
    global ARGS
    ARGS = a
    for split in a.splits.split(","):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        rows = [json.loads(l) for l in open(data / f"{split}.jsonl")]
        with Pool(a.procs) as pool:
            stats += pool.map(one, [(split, j, r) for j, r in enumerate(rows)], chunksize=8)
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: arm\n")
    print(json.dumps({"crops": len(stats), "base_hw_pctl": np.percentile(stats, [5, 25, 50, 75, 95]).round(2).tolist()}))


if __name__ == "__main__":
    main()
