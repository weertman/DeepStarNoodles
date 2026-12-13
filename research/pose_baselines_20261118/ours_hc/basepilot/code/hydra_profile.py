#!/usr/bin/env python3
"""Image-based base position along each annotated arm from the published Hydra's maps (no labels used beyond the arm's
centreline): sample Hydra's base heatmap and support map along the arm's own centreline, extended straight inward past
the human base, for arc shifts s in [-12, +12] px (s < 0 = inward of the human base).

Per arm: s_peak = sub-pixel argmax of the base heat profile (NaN if peak < 0.1); s_sup = innermost s where support
>= 0.5 when walking outward from s = -12 (NaN if never).
Per crop: median s_peak (the crop's systematic offset of Hydra vs the human ring).

    python hydra_profile.py train   ->  ../results/hydra_profile_train.npz (+ val for the memorisation check)
    python hydra_profile.py train ../labels/train_ring.jsonl  -> same for refined bases (validity check)
"""
import json, sys
import numpy as np
from scipy.ndimage import map_coordinates
from geom import B, points_at

split = sys.argv[1]; labels = sys.argv[2] if len(sys.argv) > 2 else str(B / "data" / f"{split}.jsonl")
tag = sys.argv[3] if len(sys.argv) > 3 else "human"
rows = [json.loads(l) for l in open(labels)]
M = np.load(B / f"ours_hc/basepilot/hydra_maps/{split}_u8.npy", mmap_mode="r")
SS = np.arange(-12, 12.01, 0.5)
crop, arm, sp, ssup, pk, rad = [], [], [], [], [], []
for i, r in enumerate(rows):
    m = np.asarray(M[i], np.float32) / 255.0
    for j, a in enumerate(r["arms_raw"]):
        a = np.asarray(a, float)
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))][-1]
        ss = SS[SS < L - 2]
        q = points_at(a, ss)
        h = map_coordinates(m[2], [q[:, 1], q[:, 0]], order=1, mode="constant")
        s_ = map_coordinates(m[0], [q[:, 1], q[:, 0]], order=1, mode="constant")
        k = int(np.argmax(h))
        if h[k] >= 0.1:
            w = np.abs(ss - ss[k]) <= 2.0
            sp.append(float((h[w] * ss[w]).sum() / h[w].sum()))
        else:
            sp.append(np.nan)
        pk.append(float(h[k]))
        on = np.where(s_ >= 0.5)[0]
        ssup.append(float(ss[on[0]]) if len(on) else np.nan)
        crop.append(i); arm.append(j); rad.append(len(r["arms_raw"]))
np.savez(B / f"ours_hc/basepilot/results/hydra_profile_{split}_{tag}.npz", crop=np.array(crop), arm=np.array(arm), s_peak=np.array(sp),
         s_sup=np.array(ssup), peak=np.array(pk), narms=np.array(rad))
sp = np.array(sp); crop = np.array(crop)
ok = ~np.isnan(sp)
med = {c: np.nanmedian(sp[crop == c]) for c in np.unique(crop)}
cm = np.array([med[c] for c in crop])
print(split, tag, "arms", len(sp), "peak found", round(ok.mean(), 3),
      "| |s_peak| median", round(float(np.nanmedian(np.abs(sp))), 2), "mean", round(float(np.nanmean(sp)), 2),
      "| per-crop median offset sd", round(float(np.nanstd(list(med.values()))), 2),
      "| within-crop sd", round(float(np.nanstd(sp - cm)), 2), "within-crop MAD*1.48", round(float(1.4826 * np.nanmedian(np.abs(sp - cm))), 2))
