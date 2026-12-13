# Copyright (c) 2026 Weertman
# SPDX-License-Identifier: MIT
"""Online score hysteresis for the fused arm networks (``byte_hyst`` of the 2026-11-26 temporal study).

Per-frame decisions flicker because many proposals score close to the keep threshold and cross it from frame to frame
while the curve itself stays put. This filter decides over time instead of per frame, in the style of ByteTrack
(Zhang et al. 2022): every proposal is linked to an arm track; a track keeps an exponential moving average of its
scores; low-score proposals may continue an existing track but never start one.

Per frame t (online; one ``ArmHysteresis`` per star):

1. Candidates: proposals with score >= ``tau_lo`` that survive duplicate suppression at ``nms_radius`` px.
2. Motion: a rigid fit (trimmed ICP) between the network's kept curves of the previous and the current frame, in
   source-image pixels (identity when either frame keeps fewer than 3 arms). Every live track's last curve is moved by
   it and expressed in the current crop.
3. Matching, symmetric Chamfer distance gated at ``gate`` px: first live tracks against candidates with score >=
   ``tau_hi``, then the still unmatched tracks against the remaining candidates.
4. A matched track updates ``s = (1 - alpha) s + alpha score``; an unmatched candidate with score >= ``tau_birth``
   starts a track; a track is confirmed after ``min_hits`` matches or one score >= ``tau_instant``; a track unmatched
   for more than ``max_age`` frames is deleted. Frames skipped by the detector count as misses.
5. Output: confirmed tracks matched in this frame whose average score is >= ``tau_keep``, then duplicate suppression
   at ``final_nms`` px ranked by the average score. No curve is invented for a missed frame.

The defaults are the configuration chosen for ``h9.pt`` on 0.5-1 s frame spacing (righting juveniles at 2 frames/s,
Sleepy Stars at 1 frame/s): arm-count flicker roughly halves with unchanged accuracy on synthetic videos built from the
validation crops. Known costs: a new arm on a resting star is often shown one frame late; during the fastest righting
motion, low-score curves can stack on one arm. Thresholds were not tuned for ``d4.pt`` or other frame rates.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

BIG = 1e6


@dataclass(frozen=True)
class HysteresisConfig:
    tau_lo: float = 0.10        # lowest score that may continue a track
    nms_radius: float = 5.0     # duplicate suppression of the candidates (px)
    alpha: float = 0.3          # weight of the new score in the moving average
    tau_hi: float = 0.31        # first matching round
    tau_birth: float = 0.31     # lowest score that starts a track
    tau_keep: float = 0.31      # lowest moving-average score that is emitted
    tau_instant: float = 0.40   # confirms a track at once
    min_hits: int = 1
    max_age: int = 2            # frames a track survives unmatched
    gate: float = 16.0          # largest symmetric Chamfer distance for a match (crop px)
    final_nms: float = 5.0      # duplicate suppression of the output (px)
    icp_min_arms: int = 3
    icp_step: float = 4.0       # resampling step of the curves used for the motion fit (source px)
    icp_trim: float = 0.8

    @classmethod
    def for_threshold(cls, tau: float, **overrides) -> "HysteresisConfig":
        """Defaults with the three per-frame thresholds set to a network's own keep threshold ``tau``."""
        return cls(**{**asdict(cls()), "tau_hi": tau, "tau_birth": tau, "tau_keep": tau, **overrides})


@dataclass
class HysteresisArm:
    proposal: int           # index of the network proposal emitted in this frame
    track_id: int           # stable id of the hysteresis track
    average_score: float    # the track's moving-average score


# ---------------------------------------------------------------- geometry
def resample(p: np.ndarray, step: float) -> np.ndarray:
    """Points every ``step`` px along a polyline (the last point always included)."""
    p = np.asarray(p, np.float64)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    tot = cum[-1]
    if tot <= 1e-9:
        return p[:1]
    d = np.arange(0.0, tot, step)
    if d[-1] < tot:
        d = np.append(d, tot)
    keep = np.concatenate([[True], seg > 1e-12])
    cu, pu = cum[keep], p[keep]
    return np.stack([np.interp(d, cu, pu[:, 0]), np.interp(d, cu, pu[:, 1])], 1)


def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mp, mq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - mp).T @ (Q - mq))
    D = np.diag([1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, mq - mp @ R.T


def icp(A: np.ndarray, B: np.ndarray, iters: int = 30, trim: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """Rigid (R, t) with A @ R.T + t ~ B, trimmed nearest-neighbour ICP from the identity."""
    R, t = np.eye(2), np.zeros(2)
    tree = cKDTree(B)
    for _ in range(iters):
        d, j = tree.query(A @ R.T + t)
        keep = d <= np.quantile(d, trim)
        R2, t2 = kabsch(A[keep], B[j[keep]])
        done = np.allclose(R2, R, atol=1e-7) and np.allclose(t2, t, atol=1e-5)
        R, t = R2, t2
        if done:
            break
    return R, t


def nms_keep(score: np.ndarray, one_sided: np.ndarray, tau: float, radius: float) -> np.ndarray:
    """Greedy duplicate suppression (CPU replica of the network's built-in one): proposals with score >= tau, in score
    order; a kept curve suppresses later ones whose symmetric distance 0.5 (d_ij + d_ji) is at most ``radius``."""
    keep0 = score >= tau
    d = 0.5 * (one_sided + one_sided.T)
    keep = keep0.copy()
    if radius <= 0:
        return keep
    order = np.argsort(-np.where(keep0, score, -1.0), kind="stable")
    for a, i in enumerate(order):
        if not keep[i]:
            continue
        for j in order[a + 1 :]:
            if keep[j] and d[i, j] <= radius:
                keep[j] = False
    return keep


def _chamfer_rows(A: np.ndarray, Bs: np.ndarray) -> np.ndarray:
    """Symmetric Chamfer of one curve A (P,2) against curves Bs (N,Q,2) -> (N,)."""
    d = np.sqrt(((A[None, :, None, :] - Bs[:, None, :, :]) ** 2).sum(-1))
    return 0.5 * (d.min(2).mean(1) + d.min(1).mean(1))


def _cost_matrix(tracks_crop: list[np.ndarray], Bs: np.ndarray, gate: float) -> np.ndarray:
    """Symmetric Chamfer (crop px), tracks x candidates. Pairs whose coarse distance (every third point) exceeds
    gate + 12 px cannot pass the gate and are set to BIG; the others get the exact value."""
    A = np.stack(tracks_crop)
    C = np.full((len(A), len(Bs)), BIG)
    Ac, Bc = A[:, ::3], Bs[:, ::3]
    d = np.sqrt(((Ac[:, None, :, None, :] - Bc[None, :, None, :, :]) ** 2).sum(-1))
    coarse = 0.5 * (d.min(3).mean(2) + d.min(2).mean(2))
    for i, j in zip(*np.nonzero(coarse <= gate + 12.0)):
        C[i, j] = _chamfer_rows(A[i], Bs[j : j + 1])[0]
    return C


def _gated_hungarian(cost: np.ndarray, gate: float) -> list[tuple[int, int]]:
    if cost.size == 0:
        return []
    c = np.where(cost <= gate, cost, BIG)
    r, k = linear_sum_assignment(c)
    return [(int(i), int(j)) for i, j in zip(r, k) if c[i, j] <= gate]


class _Track:
    __slots__ = ("id", "curve_src", "s", "hits", "misses", "confirmed", "cur_k")

    def __init__(self, tid: int, curve_src: np.ndarray, s: float, k: int):
        self.id, self.curve_src, self.s = tid, curve_src, float(s)
        self.hits, self.misses, self.confirmed, self.cur_k = 1, 0, False, k


class ArmHysteresis:
    """Online hysteresis filter for one star. Call ``step`` once per processed frame, in time order.

    ``crop`` is ``(left, top, side)`` of the 512-px model input in source-image pixels; ``time`` is any clock (frame
    index or seconds) and ``dt`` the expected step on that clock; a step longer than 1.5 dt counts the skipped frames as
    misses.
    """

    def __init__(self, config: HysteresisConfig | None = None, image_size: int = 512):
        self.config = config or HysteresisConfig()
        self.image_size = float(image_size)
        self.reset()

    def reset(self) -> None:
        self._tracks: list[_Track] = []
        self._next_id = 0
        self._prev: dict | None = None

    # crop px <-> source px
    def _to_src(self, p: np.ndarray, crop) -> np.ndarray:
        left, top, side = crop
        return p * (side / self.image_size) + np.array([left, top])

    def _to_crop(self, p: np.ndarray, crop) -> np.ndarray:
        left, top, side = crop
        return (p - np.array([left, top])) * (self.image_size / side)

    def _motion(self, prev: dict, curves: np.ndarray, keep: np.ndarray, crop) -> tuple[np.ndarray, np.ndarray]:
        c = self.config
        ka, kb = np.flatnonzero(prev["keep"]), np.flatnonzero(keep)
        if len(ka) < c.icp_min_arms or len(kb) < c.icp_min_arms:
            return np.eye(2), np.zeros(2)
        A = np.concatenate([resample(self._to_src(prev["curves"][k], prev["crop"]), c.icp_step) for k in ka])
        B = np.concatenate([resample(self._to_src(curves[k], crop), c.icp_step) for k in kb])
        return icp(A, B, trim=c.icp_trim)

    def step(
        self,
        curves: np.ndarray,
        scores: np.ndarray,
        curve_distance: np.ndarray,
        keep: np.ndarray,
        crop: tuple[float, float, float],
        time: float,
        dt: float = 1.0,
    ) -> list[HysteresisArm]:
        """One frame: all proposals' ``curves`` (K,P,2) crop px, ``scores`` (K,), one-sided ``curve_distance`` (K,K),
        the network's own ``keep`` (K,) and the ``crop`` box. Returns the arms to emit, older tracks first."""
        c = self.config
        curves = np.asarray(curves, np.float64)
        score = np.asarray(scores, np.float64)
        dist = np.asarray(curve_distance, np.float64)
        keep = np.asarray(keep, bool)
        crop = tuple(float(v) for v in crop)
        tracks = self._tracks
        if self._prev is not None:
            R, tr = self._motion(self._prev, curves, keep, crop)
            for tk in tracks:
                tk.curve_src = tk.curve_src @ R.T + tr
            gap = abs(float(time) - self._prev["time"])
            if gap > 1.5 * dt:
                skipped = int(round(gap / dt)) - 1
                for tk in tracks:
                    tk.misses += skipped
                tracks = [tk for tk in tracks if tk.misses <= c.max_age]
        for tk in tracks:
            tk.cur_k = None
        cand = list(np.flatnonzero(nms_keep(score, dist, c.tau_lo, c.nms_radius)))
        hi = [k for k in cand if score[k] >= c.tau_hi]
        tk_crop = [self._to_crop(tk.curve_src, crop) for tk in tracks]
        matched_t: dict[int, int] = {}
        matched_k: set[int] = set()
        if tracks and hi:
            cost = _cost_matrix(tk_crop, curves[hi], c.gate)
            for i, j in _gated_hungarian(cost, c.gate):
                matched_t[i] = hi[j]
                matched_k.add(hi[j])
        rest_t = [i for i in range(len(tracks)) if i not in matched_t]
        rest_k = [k for k in cand if k not in matched_k]
        if rest_t and rest_k:
            cost = _cost_matrix([tk_crop[i] for i in rest_t], curves[rest_k], c.gate)
            for i, j in _gated_hungarian(cost, c.gate):
                matched_t[rest_t[i]] = rest_k[j]
                matched_k.add(rest_k[j])
        live: list[_Track] = []
        for i, tk in enumerate(tracks):
            if i in matched_t:
                k = matched_t[i]
                st = score[k]
                tk.s = (1 - c.alpha) * tk.s + c.alpha * st
                tk.hits += 1
                tk.misses = 0
                tk.cur_k = k
                tk.curve_src = self._to_src(curves[k], crop)
                if tk.hits >= c.min_hits or st >= c.tau_instant:
                    tk.confirmed = True
                live.append(tk)
            else:
                tk.misses += 1
                if tk.misses <= c.max_age:
                    live.append(tk)
        for k in cand:
            if k not in matched_k and score[k] >= c.tau_birth:
                tk = _Track(self._next_id, self._to_src(curves[k], crop), score[k], k)
                self._next_id += 1
                tk.confirmed = tk.hits >= c.min_hits or score[k] >= c.tau_instant
                live.append(tk)
        self._tracks = live
        pairs = [(tk, tk.cur_k) for tk in live if tk.cur_k is not None and tk.confirmed and tk.s >= c.tau_keep]
        if len(pairs) > 1 and c.final_nms > 0:
            ks = np.array([k for _, k in pairs])
            ok = nms_keep(np.array([tk.s for tk, _ in pairs]), dist[np.ix_(ks, ks)], -np.inf, c.final_nms)
            pairs = [pr for pr, o in zip(pairs, ok) if o]
        self._prev = {"curves": curves, "keep": keep, "crop": crop, "time": float(time)}
        return [HysteresisArm(int(k), tk.id, float(tk.s)) for tk, k in pairs]

    def step_frame(self, frame, crop: tuple[float, float, float], time: float, dt: float = 1.0) -> list[HysteresisArm]:
        """``step`` on a ``FusedArmFrame``."""
        return self.step(frame.curves, frame.scores, frame.curve_distance, frame.keep, crop, time, dt)
