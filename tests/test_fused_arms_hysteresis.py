# Copyright (c) 2026 Weertman
# SPDX-License-Identifier: MIT
"""Online score hysteresis of the fused arm networks, on synthetic stars."""
from __future__ import annotations

import numpy as np

from deepstarnoodles.fused_arms.hysteresis import ArmHysteresis, HysteresisConfig, nms_keep

CROP = (0.0, 0.0, 512.0)  # crop box (left, top, side): crop px == source px


def arm(angle_deg: float, center=(256.0, 256.0), r0: float = 20.0, r1: float = 150.0, n: int = 100) -> np.ndarray:
    a = np.deg2rad(angle_deg)
    r = np.linspace(r0, r1, n)
    return np.stack([center[0] + r * np.cos(a), center[1] + r * np.sin(a)], 1)


def frame(curves, scores, tau: float = 0.31, nms: float = 5.0):
    """Proposals as a fused network reports them: curves, scores, one-sided distances, its own keep decision."""
    curves = np.asarray(curves, np.float64)
    scores = np.asarray(scores, np.float64)
    d = np.sqrt(((curves[:, None, :, None, :] - curves[None, :, None, :, :]) ** 2).sum(-1))
    one_sided = d.min(3).mean(2)
    return curves, scores, one_sided, nms_keep(scores, one_sided, tau, nms)


def ids(out):
    return sorted(a.track_id for a in out)


def test_nms_keep_suppresses_duplicates_in_score_order():
    curves, scores, dist, keep = frame([arm(0), arm(0) + 1.0, arm(90)], [0.5, 0.9, 0.6])
    assert keep.tolist() == [False, True, True]
    assert nms_keep(scores, dist, 0.55, 5.0).tolist() == [False, True, True]
    assert nms_keep(scores, dist, 0.95, 5.0).tolist() == [False, False, False]


def test_low_scores_continue_tracks_but_never_start_them():
    h = ArmHysteresis()
    out0 = h.step(*frame([arm(0), arm(90)], [0.9, 0.2]), CROP, time=0)
    assert [a.proposal for a in out0] == [0]
    out1 = h.step(*frame([arm(0), arm(90)], [0.25, 0.2]), CROP, time=1)  # arm 0 below the per-frame threshold
    assert [a.proposal for a in out1] == [0]
    assert np.isclose(out1[0].average_score, 0.7 * 0.9 + 0.3 * 0.25)
    out2 = h.step(*frame([arm(0), arm(90)], [0.9, 0.2]), CROP, time=2)
    assert ids(out0) == ids(out1) == ids(out2)


def test_track_survives_max_age_missed_frames_then_expires():
    for reappear, emitted in ((3, True), (4, False)):
        h = ArmHysteresis()
        assert len(h.step(*frame([arm(0)], [0.9]), CROP, time=0)) == 1
        for t in range(1, reappear):
            assert h.step(*frame([arm(0)], [0.05]), CROP, time=t) == []  # below tau_lo: a miss
        out = h.step(*frame([arm(0)], [0.25]), CROP, time=reappear)
        assert (len(out) == 1) is emitted


def test_skipped_frames_count_as_misses():
    for gap, emitted in ((2, True), (4, False)):
        h = ArmHysteresis()
        h.step(*frame([arm(0)], [0.9]), CROP, time=0)
        out = h.step(*frame([arm(0)], [0.25]), CROP, time=gap)  # gap - 1 frames skipped by the detector
        assert (len(out) == 1) is emitted


def test_whole_star_motion_is_compensated():
    angles = [0, 60, 120, 180, 240, 300]
    h = ArmHysteresis()
    out0 = h.step(*frame([arm(a) for a in angles], [0.9] * 6), CROP, time=0)
    moved = [arm(a, center=(281.0, 266.0)) for a in angles]  # 27 px shift: beyond the 16 px gate without the fit
    out1 = h.step(*frame(moved, [0.9] * 6), CROP, time=1)
    assert len(out0) == len(out1) == 6
    assert ids(out0) == ids(out1)


def test_crop_box_changes_are_followed():
    # two arms: too few for the motion fit, so only the crop -> source conversion keeps the tracks
    h = ArmHysteresis()
    out0 = h.step(*frame([arm(0), arm(90)], [0.9, 0.9]), (100.0, 50.0, 512.0), time=0)
    shifted = [arm(0, center=(226.0, 256.0)), arm(90, center=(226.0, 256.0))]  # box moved 30 px right
    out1 = h.step(*frame(shifted, [0.25, 0.25]), (130.0, 50.0, 512.0), time=1)
    assert ids(out0) == ids(out1) and len(out1) == 2


def test_for_threshold_sets_the_per_frame_thresholds():
    c = HysteresisConfig.for_threshold(0.24, max_age=3)
    assert (c.tau_hi, c.tau_birth, c.tau_keep, c.max_age) == (0.24, 0.24, 0.24, 3)
    assert c.tau_lo == HysteresisConfig().tau_lo


def test_reset_forgets_tracks():
    h = ArmHysteresis()
    h.step(*frame([arm(0)], [0.9]), CROP, time=0)
    h.reset()
    assert h.step(*frame([arm(0)], [0.25]), CROP, time=1) == []
