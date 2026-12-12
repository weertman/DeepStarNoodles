# Copyright (c) 2026 Weertman
# SPDX-License-Identifier: MIT
"""Arm-model switch for the video commands (``SCRIPTS/infer_video.py``, ``SCRIPTS/infer_videos.py``).

``--arm-model hydra-gru`` (default) runs the published Hydra + Noodle Tracer; ``h9`` and ``d4`` run a fused arm network
instead. For a fused network, ``--arm-filter`` chooses how arms are selected per frame: the network's own threshold
(``none``) or the online score hysteresis (``hysteresis``); ``auto`` uses hysteresis for ``h9``, whose thresholds it was
tuned for, and none for ``d4``.
"""
from __future__ import annotations

import argparse
import warnings
from dataclasses import asdict, fields
from pathlib import Path

from deepstarnoodles.fused_arms.hysteresis import ArmHysteresis, HysteresisConfig
from deepstarnoodles.fused_arms.predictor import FusedArmFrame, FusedArmPredictor
from deepstarnoodles.paths import DEFAULT_D4_CHECKPOINT, DEFAULT_H9_CHECKPOINT

ARM_MODELS = ("hydra-gru", "h9", "d4")
ARM_FILTERS = ("auto", "none", "hysteresis")
DEFAULT_FUSED_CHECKPOINTS = {"h9": DEFAULT_H9_CHECKPOINT, "d4": DEFAULT_D4_CHECKPOINT}


def add_arm_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--arm-model",
        choices=ARM_MODELS,
        default="hydra-gru",
        help=(
            "hydra-gru: published Hydra + Noodle Tracer (higher recall); h9: fused DINOv3 network (best F1 and "
            "precision); d4: fused YOLO26s network distilled from h9 (about twice as fast as h9)."
        ),
    )
    parser.add_argument(
        "--fused-checkpoint",
        type=Path,
        default=None,
        help="Checkpoint of --arm-model h9/d4 (default MODELS/fused/<model>.pt).",
    )
    parser.add_argument(
        "--fused-threshold",
        type=float,
        default=None,
        help="Keep threshold of the fused network (default: the checkpoint's validation-chosen value).",
    )
    parser.add_argument(
        "--arm-filter",
        choices=ARM_FILTERS,
        default="auto",
        help=(
            "Fused networks only. none: each frame's own keep decision; hysteresis: online score hysteresis across "
            "frames (tuned for h9 at 0.5-1 s between frames); auto: hysteresis for h9, none for d4."
        ),
    )


def validate_arm_model_arguments(args: argparse.Namespace) -> None:
    if args.arm_model == "hydra-gru":
        if args.fused_checkpoint is not None or args.fused_threshold is not None:
            raise ValueError("--fused-checkpoint and --fused-threshold need --arm-model h9 or d4")
        if args.arm_filter == "hysteresis":
            raise ValueError("--arm-filter hysteresis needs --arm-model h9 or d4")
    if args.fused_threshold is not None and not 0.0 < args.fused_threshold < 1.0:
        raise ValueError("--fused-threshold must be between 0 and 1")


def load_fused_from_args(args: argparse.Namespace) -> FusedArmPredictor:
    checkpoint = args.fused_checkpoint or DEFAULT_FUSED_CHECKPOINTS[args.arm_model]
    if not Path(checkpoint).exists():
        raise SystemExit(
            f"missing fused checkpoint: {checkpoint}; download it (README, '4. Choose the arm model') "
            "or pass --fused-checkpoint"
        )
    return FusedArmPredictor(checkpoint, device=args.device, tau=args.fused_threshold)


class FusedArmSelector:
    """Choose each frame's arms from a fused network's proposals, per star (one hysteresis state per key)."""

    def __init__(self, predictor: FusedArmPredictor, arm_model: str, arm_filter: str = "auto", stale_after: int = 300):
        if arm_filter not in ARM_FILTERS:
            raise ValueError(arm_filter)
        if arm_filter == "auto":
            arm_filter = "hysteresis" if arm_model == "h9" else "none"
        self.mode = arm_filter
        self.config: HysteresisConfig | None = None
        if self.mode == "hysteresis":
            stored = predictor.hysteresis_defaults
            threshold_overridden = abs(predictor.tau - float((stored or {}).get("tau_keep", predictor.tau))) > 1e-9
            if stored and not threshold_overridden:
                known = {f.name for f in fields(HysteresisConfig)}
                self.config = HysteresisConfig(**{k: v for k, v in stored.items() if k in known})
            else:
                self.config = HysteresisConfig.for_threshold(predictor.tau)
                warnings.warn(
                    f"score hysteresis uses the keep threshold {predictor.tau:g} of {arm_model}; its settings were "
                    "tuned for h9 at its own threshold only",
                    stacklevel=2,
                )
        self.image_size = predictor.image_size
        self.stale_after = int(stale_after)
        self._filters: dict[object, tuple[ArmHysteresis, int]] = {}

    def select(self, key: object, frame_index: int, crop, frame: FusedArmFrame) -> list[dict]:
        """Arm records (``polyline``, ``identity``, ``score``, ``proposal``) of one star in one frame.
        ``crop`` is a ``CropResult`` (its ``crop_left``, ``crop_top``, ``crop_side`` place the model input)."""
        if self.mode == "none":
            return frame.arms()
        entry = self._filters.get(key)
        filt = entry[0] if entry else ArmHysteresis(self.config, image_size=self.image_size)
        box = (float(crop.crop_left), float(crop.crop_top), float(crop.crop_side))
        chosen = filt.step_frame(frame, box, time=float(frame_index), dt=1.0)
        self._filters[key] = (filt, int(frame_index))
        arms = frame.arms([a.proposal for a in chosen])
        for arm, a in zip(arms, chosen):
            arm["hysteresis_score"] = a.average_score
        return arms

    def prune(self, frame_index: int) -> None:
        """Forget stars not seen for ``stale_after`` frames (their tracks expired long before). The multi-video command
        shares one selector across streams, which advance in lockstep, so one frame index serves them all."""
        cutoff = int(frame_index) - self.stale_after
        for key in [k for k, (_, last) in self._filters.items() if last < cutoff]:
            del self._filters[key]

    def metadata(self, predictor: FusedArmPredictor, arm_model: str) -> dict:
        return {
            "name": arm_model,
            "checkpoint": str(predictor.checkpoint_path),
            "threshold": predictor.tau,
            "nms_px": predictor.nms,
            "filter": self.mode,
            "hysteresis": asdict(self.config) if self.config is not None else None,
        }
