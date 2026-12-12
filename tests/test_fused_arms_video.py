# Copyright (c) 2026 Weertman
# SPDX-License-Identifier: MIT
"""The --arm-model switch of the video commands, with stand-ins for the detector and the networks."""
from __future__ import annotations

import argparse
import importlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from deepstarnoodles.crop import CropResult
from deepstarnoodles.fused_arms.hysteresis import HysteresisConfig
from deepstarnoodles.fused_arms.predictor import FusedArmFrame
from deepstarnoodles.fused_arms.video import FusedArmSelector, validate_arm_model_arguments


class FakeFused:
    """Two proposals per crop: a confident arm and a faint one that only hysteresis could ever continue."""

    image_size = 16
    nms = 5.0

    def __init__(self, name: str):
        self.tau = 0.31 if name == "h9" else 0.24
        self.hysteresis_defaults = asdict(HysteresisConfig()) if name == "h9" else None
        self.checkpoint_path = Path(f"{name}.pt")

    def predict(self, crops):
        t = np.linspace(0.0, 1.0, 100)[:, None]
        curves = np.stack([[8.0, 8.0] + t * [6.0, 0.0], [8.0, 8.0] + t * [0.0, 6.0]]).astype(np.float32)
        activated = np.zeros((18, 16, 16), np.float32)
        activated[5, 8, 8] = 1.0  # mouth
        return [
            FusedArmFrame(
                curves=curves,
                scores=np.array([0.9, 0.2], np.float32),
                keep=np.array([True, False]),
                curve_distance=np.array([[0.0, 2.6], [2.6, 0.0]], np.float32),
                identity=np.zeros((2, 8), np.float32),
                activated=activated,
            )
            for _ in crops
        ]


@pytest.mark.parametrize("module_name", ["infer_video", "infer_videos"])
@pytest.mark.parametrize("multi_star", [False, True])
@pytest.mark.parametrize("arm_model, expected_filter", [("h9", "hysteresis"), ("d4", "none")])
def test_fused_arm_models_replace_hydra_and_tracer(
    module_name: str,
    multi_star: bool,
    arm_model: str,
    expected_filter: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = importlib.import_module(module_name)
    crop = CropResult(
        crop_rgb=np.zeros((16, 16, 3), dtype=np.uint8),
        bbox_xyxy=(0.0, 0.0, 16.0, 16.0),
        center=(8.0, 8.0),
        confidence=0.9,
        crop_left=10.0,
        crop_top=20.0,
        crop_side=16.0,
        mask_polygon=None,
        star_track_id=7 if multi_star else None,
    )

    class Capture:
        def __init__(self, _path):
            self.remaining = 3

        def isOpened(self):
            return True

        def get(self, _property):
            return 2.0

        def read(self):
            if not self.remaining:
                return False, None
            self.remaining -= 1
            return True, np.ones((16, 16, 3), dtype=np.uint8)

        def release(self):
            pass

    class Cropper:
        def __init__(self, *_args, **_kwargs):
            self.model = object()
            self.tracker_config = Path("botsort.yaml")

        def crop(self, _frame):
            return crop

        def track_crops(self, _frame):
            return [crop]

        def reset(self):
            pass

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Hydra and the tracer must not load for a fused arm model")

    loaded = []

    def load_fused(args):
        loaded.append(args.arm_model)
        return FakeFused(args.arm_model)

    monkeypatch.setattr(cli.cv2, "VideoCapture", Capture)
    monkeypatch.setattr(cli, "StarCropper", Cropper)
    monkeypatch.setattr(cli, "TrackedStarCropper", Cropper)
    monkeypatch.setattr(cli, "HydraPredictor", forbidden)
    monkeypatch.setattr(cli, "load_noodle_tracer_checkpoint", forbidden)
    monkeypatch.setattr(cli, "load_fused_from_args", load_fused)

    argv = [module_name, "--video", "input.mp4", "--device", "cpu", "--arm-model", arm_model]
    if module_name == "infer_video":
        output = tmp_path / "tracks.json"
        argv += ["--output", str(output)]
    else:
        output = tmp_path / "00_input_tracks.json"
        argv += ["--output-dir", str(tmp_path)]
    if multi_star:
        argv += ["--multi-star"]
    monkeypatch.setattr("sys.argv", argv)

    assert cli.main() == 0
    assert loaded == [arm_model]
    payload = json.loads(output.read_text())
    assert payload["arm_model"]["name"] == arm_model
    assert payload["arm_model"]["filter"] == expected_filter
    frames = payload["frames"]
    assert len(frames) == 3
    for record in frames:
        arms = record["stars"][0]["arms"] if multi_star else record["arms"]
        assert len(arms) == 1  # the faint proposal is never started
        assert arms[0]["score"] == pytest.approx(0.9)
        assert arms[0]["polyline_source"][0] == pytest.approx([18.0, 28.0])
    tracks = {
        (record["stars"][0]["arms"] if multi_star else record["arms"])[0]["track_id"] for record in frames
    }
    assert len(tracks) == 1


def test_arm_filter_defaults_and_validation():
    assert FusedArmSelector(FakeFused("h9"), "h9", "auto").mode == "hysteresis"
    assert FusedArmSelector(FakeFused("d4"), "d4", "auto").mode == "none"
    with pytest.warns(UserWarning, match="tuned for h9"):
        selector = FusedArmSelector(FakeFused("d4"), "d4", "hysteresis")
    assert selector.config.tau_keep == pytest.approx(0.24)

    def ns(**kw):
        base = dict(arm_model="hydra-gru", fused_checkpoint=None, fused_threshold=None, arm_filter="auto")
        return argparse.Namespace(**{**base, **kw})

    validate_arm_model_arguments(ns())
    validate_arm_model_arguments(ns(arm_model="h9", fused_threshold=0.4, arm_filter="none"))
    for bad in (ns(arm_filter="hysteresis"), ns(fused_threshold=0.4), ns(arm_model="d4", fused_threshold=1.5)):
        with pytest.raises(ValueError):
            validate_arm_model_arguments(bad)
