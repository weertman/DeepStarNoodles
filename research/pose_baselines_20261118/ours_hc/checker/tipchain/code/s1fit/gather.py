"""Batched sparse sampling of the Hydra logits for the rescore features (stage-1 integration).

The rescore features (feats.arm_features_fast) read the 18 logit maps only at polyline vertices (nearest pixel)
and in small windows around the two arm ends. Instead of copying the full (B,18,512,512) maps to the host
(19 MB/crop), gather exactly those pixels on the device in one indexing call per batch and give each crop a
numpy-like SparseMaps object that answers the same index patterns (R[:18, yi, xi] and R[c][yy, xx])."""
import numpy as np, torch

_OFF = np.array([(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)])

class _Chan:
    def __init__(self, sm, c): self.sm, self.c = sm, c
    def __getitem__(self, k):
        yy, xx = k
        return self.sm.vals[self.c][self.sm.lookup(np.asarray(yy), np.asarray(xx))]

class SparseMaps:
    def __init__(self, keys, vals, shape):
        self.keys, self.vals, self.shape = keys, vals, shape          # keys sorted y*W+x; vals (C, K)
    def lookup(self, y, x):
        k = y.astype(np.int64) * self.shape[-1] + x
        i = np.searchsorted(self.keys, k)
        assert np.array_equal(self.keys[np.minimum(i, len(self.keys) - 1)], k), "pixel not gathered"
        return i
    def __getitem__(self, k):
        if isinstance(k, tuple):
            c, y, x = k
            return self.vals[c][:, self.lookup(np.asarray(y), np.asarray(x))]
        return _Chan(self, k)

def needed_pixels(arms, H, W):
    polys = [np.asarray(a["polyline"], np.float64).reshape(-1, 2) for a in arms]
    if not polys: return np.zeros(0, np.int64)
    P = np.concatenate(polys)
    xi = np.clip(np.rint(P[:, 0]).astype(np.int64), 0, W - 1); yi = np.clip(np.rint(P[:, 1]).astype(np.int64), 0, H - 1)
    cnt = np.array([len(p) for p in polys]); st = np.r_[0, np.cumsum(cnt)[:-1]]; en = st + cnt - 1
    e = np.r_[st, en]
    ey = np.clip(yi[e][:, None] + _OFF[None, :, 0], 0, H - 1); ex = np.clip(xi[e][:, None] + _OFF[None, :, 1], 0, W - 1)
    return np.unique(np.r_[yi * W + xi, (ey * W + ex).ravel()])

def sparse_maps_batch(raw, arms_batch, channels=18):
    """raw: (B,>=18,H,W) tensor on any device. Returns a SparseMaps per crop (None for crops without arms)."""
    B, _, H, W = raw.shape
    keys = [needed_pixels(a, H, W) for a in arms_batch]
    if not any(len(k) for k in keys): return [None] * B
    bi = np.concatenate([np.full(len(k), b) for b, k in enumerate(keys)]); kk = np.concatenate(keys)
    dev = raw.device
    v = raw[torch.as_tensor(bi, device=dev), :channels, torch.as_tensor(kk // W, device=dev), torch.as_tensor(kk % W, device=dev)]
    v = v.float().cpu().numpy().T                                    # (C, N)
    out, o = [], 0
    for k in keys:
        out.append(SparseMaps(k, v[:, o:o + len(k)], (channels, H, W)) if len(k) else None); o += len(k)
    return out
