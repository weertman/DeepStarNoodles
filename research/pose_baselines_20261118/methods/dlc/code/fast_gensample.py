"""Faster drop-in for DLC 3.0.2's CTD GenerativeSampler.__call__ (PoseFix/BUCTD synthetic conditions).

DLC builds, for every keypoint of every training arm, candidate points for all five error types (jitter, miss,
inversion, swap, good) with nested Python loops over all ~30 source coordinates (the arm itself plus every other
arm in the crop), then picks one type with probabilities renormalised over the types that produced a candidate.
That costs ~0.12 s per training instance here (27 neighbouring arms), which starved the CTD data loader.

This version draws the error type first and only builds candidates for the drawn type; if that type has no
candidate it is removed and the type is redrawn from the remaining ones (renormalised). Drawing sequentially
without replacement until an available type is hit gives exactly P(t) = p_t / sum(p over available types), the
distribution of the original. The candidate generation of each type (radii, rejection masks, the per-source
subsampling of miss candidates, and the original's index quirks) is unchanged, only vectorised.
Import this module before the dataset is built (dataloader workers fork after the patch).
"""
import math
import random

import numpy as np
from deeplabcut.pose_estimation_pytorch.data import generative_sampling as _gs


def _dist(tot, x, y):
    # (S, M): distance of each candidate to each source coordinate
    return np.sqrt((tot[:, 0, None] - x[None]) ** 2 + (tot[:, 1, None] - y[None]) ** 2)


def _ring(c, r0, r1, n):
    angle = np.random.uniform(0, 2 * math.pi, [n])
    r = np.random.uniform(r0, r1, [n])
    return c[0] + r * np.cos(angle), c[1] + r * np.sin(angle), r


def _pick(x, y):
    if len(x) == 0:
        return None
    i = random.randrange(0, len(x))
    return x[i], y[i]


def fast_call(self, keypoints, near_keypoints, area, image_size):
    if not keypoints.shape[0] == self.num_keypoints:
        raise ValueError(f"Expected {self.num_keypoints} kpts, had {keypoints}")
    ks10 = self.get_distance_wrt_keypoint_sim(0.10, area)
    ks50 = self.get_distance_wrt_keypoint_sim(0.50, area)
    ks85 = self.get_distance_wrt_keypoint_sim(0.85, area)
    synth = keypoints.copy()
    N = 500
    good_p = 1 - (self.jitter_prob + self.miss_prob + self.inv_prob + self.swap_prob)
    assert good_p >= 0
    base_p = np.array([self.jitter_prob, self.miss_prob, self.inv_prob, self.swap_prob, good_p], float)
    K = self.num_keypoints
    for j in range(K):
        if keypoints[j, 2] <= 0:
            synth[j] = 0
            continue
        gt = synth[j, :2][None].astype(float)
        swap_c = near_keypoints[near_keypoints[:, j, 2] > 0, j, :2]
        if self.keypoints_symmetry is None or len(self.keypoints_symmetry) == 0:
            sym = np.random.choice(list(range(K)), size=(K // 2, 2), replace=False)
        else:
            sym = self.keypoints_symmetry
        pair_idx = None
        for q, w in sym:
            if j == q or j == w:
                pair_idx = w if j == q else q
        has_inv = pair_idx is not None and keypoints[pair_idx, 2] > 0
        inv_c = synth[pair_idx, :2][None] if has_inv else np.empty([0, 2])
        swapinv_c = (near_keypoints[near_keypoints[:, pair_idx, 2] > 0, pair_idx, :2]
                     if pair_idx is not None else np.empty([0, 2]))
        tot = np.concatenate([gt, swap_c, inv_c, swapinv_c]).astype(float)
        S = len(tot)
        inv_idx = 1 + len(swap_c)          # = len(coord_list[0]) + len(coord_list[1]) in the original
        avail = base_p.copy()
        if not has_inv:
            avail[2] = 0
        if not (len(swap_c) > 0 or len(swapinv_c) > 0):
            avail[3] = 0
        pt = None
        while avail.sum() > 0:
            t = np.random.choice(5, p=avail / avail.sum())
            if t == 0:      # jitter around gt, farther from every other source than r
                x, y, r = _ring(tot[0], ks85[j], ks50[j], N)
                m = np.all(np.delete(_dist(tot, x, y), 0, axis=0) > r[None], axis=0) if S > 1 else np.ones(N, bool)
                pt = _pick(x[m], y[m])
            elif t == 1:    # miss around any source, farther than ks50 from every other source
                pts = []
                for mi in range(S):
                    x, y, r = _ring(tot[mi], ks50[j], ks10[j], 4 * N)
                    if S > 1:
                        m = np.all(np.delete(_dist(tot, x, y), mi, axis=0) > ks50[j], axis=0)
                        x, y = x[m], y[m]
                    if len(x) > 0:
                        if mi == 0:
                            pts.append(np.stack([x, y], 1))
                        else:
                            ri = np.random.choice(range(len(x)), size=len(x) // 4)
                            pts.append(np.stack([x[ri], y[ri]], 1))
                if pts:
                    pts = np.concatenate(pts, 0)
                    if len(pts):
                        i = random.randrange(0, len(pts))
                        pt = (pts[i, 0], pts[i, 1])
            elif t == 2:    # inversion around the paired keypoint
                x, y, r = _ring(tot[inv_idx], 0, ks50[j], N)
                m = np.all(np.delete(_dist(tot, x, y), inv_idx, axis=0) > r[None], axis=0) if S > 1 else np.ones(N, bool)
                pt = _pick(x[m], y[m])
            elif t == 3:    # swap around other arms' keypoints, away from gt and the inversion source
                keep = [i for i in (0, inv_idx) if i < S]
                xs, ys = [], []
                for si in range(S):
                    if si == 0 or si == inv_idx:
                        continue
                    x, y, r = _ring(tot[si], 0, ks50[j], N)
                    m = np.all(_dist(tot[keep], x, y) > r[None], axis=0)
                    xs.append(x[m]); ys.append(y[m])
                if xs:
                    pt = _pick(np.concatenate(xs), np.concatenate(ys))
            else:           # good: within ks85 of gt, closer to gt than to any other source
                x, y, r = _ring(tot[0], 0, ks85[j], N // 4)
                m = np.all(np.delete(_dist(tot, x, y), 0, axis=0) > r[None], axis=0) if S > 1 else np.ones(N // 4, bool)
                pt = _pick(x[m], y[m])
            if pt is not None:
                break
            avail[t] = 0
        if pt is None:
            synth[j] = 0
            continue
        synth[j, 0], synth[j, 1], synth[j, 2] = pt[0], pt[1], 2
    nan_mask = np.isnan(synth).any(axis=1)
    synth[nan_mask, 2] = 0
    np.clip(synth[:, 0], 0, image_size[1], out=synth[:, 0])
    np.clip(synth[:, 1], 0, image_size[0], out=synth[:, 1])
    return synth


_orig_call = _gs.GenerativeSampler.__call__
_gs.GenerativeSampler.__call__ = fast_call
