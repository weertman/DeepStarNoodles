"""On-the-fly degraded TRAIN crops -> published Hydra -> (uid, gt, raw, x) batches for collect.py.

Why: Hydra was trained on the train crops and reproduces them almost perfectly, even under the refreshed
generator's flips/quarter turns/colour jitter (g0031: GT coverage@8 98%, median cost 1.8 px vs val 86%, 3.2 px),
so no head or HistGB part trained on train-crop maps sees val-like errors. Here the pixels are degraded before
Hydra (blur / down-up resampling / noise / JPEG / zoom-out) to break the memorisation.

spec: ops joined by '+', each drawn per crop:  blurS (gaussian sigma U(0.5S, S)), downF (resize by U(F,1) and back),
noiseS (gaussian sigma U(0, S)), jpegQ (quality U(Q, 90)), zoomZ (zoom out by U(Z, 1) about the centre, pad with
the border mean; GT scaled), flip (random flips + quarter turns; GT transformed), cj (colour jitter 0.8-1.2).
"""
import io, json, queue, sys, threading
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image

B = Path("$CAMPAIGN")
import os
HYDRA = Path(os.environ.get("HB_HYDRA", "$DSN_REPO/MODELS/hydra.pt"))


def parse(spec):
    ops = []
    for t in spec.split("+"):
        k = "".join(c for c in t if c.isalpha()); v = t[len(k):]
        ops.append((k, float(v) if v else None))
    return ops


def gblur(x, s):
    r = int(np.ceil(3 * s)); k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / s) ** 2); k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).expand(3, 1, 1, -1), groups=3)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).expand(3, 1, -1, 1), groups=3)


def augment(img_u8, gt, ops, rng, dev):
    """img_u8 (H,W,3) uint8, gt list of (k,2) base->tip -> x (3,H,W) float [0,1] on dev, transformed gt."""
    H, W = img_u8.shape[:2]
    gt = [g.copy() for g in gt]
    for k, v in ops:
        if k == "jpeg":
            q = int(rng.uniform(v, 90)); b = io.BytesIO(); Image.fromarray(img_u8).save(b, format="JPEG", quality=q)
            img_u8 = np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))
    x = torch.from_numpy(np.ascontiguousarray(img_u8)).to(dev).permute(2, 0, 1).float()[None] / 255.0
    for k, v in ops:
        if k == "blur": x = gblur(x, rng.uniform(0.5 * v, v))
        elif k == "down":
            f = rng.uniform(v, 1.0); h = max(16, int(round(H * f)))
            x = F.interpolate(F.interpolate(x, size=(h, h), mode="bilinear", antialias=True, align_corners=False), size=(H, W), mode="bilinear", align_corners=False)
        elif k == "noise": x = x + torch.randn_like(x) * rng.uniform(0, v)
        elif k == "cj":
            x = (x - x.mean()) * rng.uniform(0.8, 1.2) + x.mean() * rng.uniform(0.8, 1.2)
        elif k == "zoom":
            z = rng.uniform(v, 1.0); h = int(round(H * z)); o = (H - h) // 2
            small = F.interpolate(x, size=(h, h), mode="bilinear", antialias=True, align_corners=False)
            fill = torch.cat([x[..., 0, :], x[..., -1, :], x[..., :, 0], x[..., :, -1]], -1).mean(-1)[..., None, None]
            x = fill.expand_as(x).clone(); x[..., o:o + h, o:o + h] = small
            sc = h / H; gt = [(g + 0.5) * sc - 0.5 + o for g in gt]
        elif k == "flip":
            if rng.random() < 0.5: x = x.flip(-1); gt = [np.c_[W - 1 - g[:, 0], g[:, 1]] for g in gt]
            if rng.random() < 0.5: x = x.flip(-2); gt = [np.c_[g[:, 0], H - 1 - g[:, 1]] for g in gt]
            kq = int(rng.integers(4))
            for _ in range(kq):   # rot90 counter-clockwise: (x, y) -> (y, W-1-x)
                x = torch.rot90(x, 1, dims=(-2, -1)); gt = [np.c_[g[:, 1], W - 1 - g[:, 0]] for g in gt]
    return x.clamp(0, 1)[0], gt


def loader(spec, batch, limit=None, seed=0, split="train", dev="cuda"):
    sys.path.insert(0, str(B / "core_snapshot"))
    from deepstarnoodles.hydra import HydraPredictor, HydraInferConfig
    rows = [json.loads(l) for l in open(B / f"data/{split}.jsonl")]
    assert split == "train"
    if limit: rows = rows[:limit]
    ops = parse(spec); rng = np.random.default_rng(seed)
    hydra = HydraPredictor(HYDRA, HydraInferConfig(device=dev))
    q = queue.Queue(maxsize=3)
    def work():
        for i in range(0, len(rows), batch):
            q.put([(r["uid"], np.asarray(Image.open(B / "data" / r["image"]).convert("RGB")),
                    [np.asarray(g, float) for g in r["arms_gt"]]) for r in rows[i:i + batch]])
        q.put(None)
    threading.Thread(target=work, daemon=True).start()
    def gen():
        while (b := q.get()) is not None:
            xs, gts = zip(*[augment(im, g, ops, rng, dev) for _, im, g in b])
            x = torch.stack(xs)
            with torch.no_grad():
                raw, _ = hydra.predict_tensor_batch(x)
            yield [(u, [g for g in gg if len(g) >= 2], raw[k].float(), x[k]) for k, ((u, _, _), gg) in enumerate(zip(b, gts))]
    return len(rows), gen()
