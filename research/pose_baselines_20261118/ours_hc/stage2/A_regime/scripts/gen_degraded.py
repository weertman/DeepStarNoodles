#!/usr/bin/env python3
"""A_regime: refreshed generation with extra pixel DEGRADATION (down/up-scaling, blur, JPEG, noise, wider colour
jitter) on top of the published refresh augmentation, Hydra (hydra.pt) rerun on the degraded image. Purpose: train-crop
maps as noisy as val's (published Hydra fits train crops almost perfectly: 8-px match 94% vs val ~82%).
Same CLI as stage2/scripts/generate_refreshed_tracer_cache.py, plus env DEG_LEVEL (default 1.0, scales strength)."""
import hashlib, io, os, random, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
S2S = Path("$CAMPAIGN/ours_hc/stage2/scripts")
sys.path.insert(0, str(S2S))
import generate_refreshed_tracer_cache as G  # noqa: E402

LEVEL = float(os.environ.get("DEG_LEVEL", "1.0"))
_draw0, _aug0 = G.draw_augmentation, G.augment_image_and_arms


def draw(seed, cycle, row_index):
    p = _draw0(seed, cycle, row_index)
    rng = random.Random(int.from_bytes(hashlib.sha256(f"deg:{seed}:{cycle}:{row_index}".encode()).digest()[:8], "big"))
    L = LEVEL * (rng.random() if os.environ.get("DEG_MIX") == "1" else 1.0)   # DEG_MIX=1: per-image level U(0, LEVEL)
    p.update(deg_level=L,
             brightness=1 + (p["brightness"] - 1) * (1 + 2 * L), contrast=1 + (p["contrast"] - 1) * (1 + 2 * L),
             saturation=1 + (p["saturation"] - 1) * (1 + 2 * L),
             down=(rng.uniform(max(1 - 0.6 * L, 0.15), 1.0) if rng.random() < 0.7 else 1.0),
             blur=(rng.uniform(0, 1.5 * L) if rng.random() < 0.5 else 0.0),
             jpeg=(max(5, int(rng.uniform(95 - 80 * L, 95))) if rng.random() < 0.7 else 0),
             noise=(rng.uniform(0, 10 * L) if rng.random() < 0.5 else 0.0),
             noise_seed=rng.randrange(2**31))
    return p


def aug(image, arms, params, *, size=G.REFRESH_IMAGE_SIZE):
    pixels, paths = _aug0(image, arms, params, size=size)
    pil = Image.fromarray(pixels)
    if params["down"] < 0.999:
        s = max(int(round(size * params["down"])), 32)
        pil = pil.resize((s, s), Image.Resampling.BILINEAR).resize((size, size), Image.Resampling.BILINEAR)
    if params["blur"] > 0.05:
        pil = pil.filter(ImageFilter.GaussianBlur(params["blur"]))
    if params["jpeg"]:
        buf = io.BytesIO(); pil.save(buf, format="JPEG", quality=int(params["jpeg"])); buf.seek(0); pil = Image.open(buf).convert("RGB")
    out = np.asarray(pil, dtype=np.float32)
    if params["noise"] > 0:
        out = out + np.random.default_rng(params["noise_seed"]).normal(0, params["noise"], out.shape)
    return np.clip(out, 0, 255).astype(np.uint8), paths


G.draw_augmentation, G.augment_image_and_arms = draw, aug
if __name__ == "__main__":
    G.main()
