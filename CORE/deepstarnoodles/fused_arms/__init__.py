# Copyright (c) 2026 Weertman
# SPDX-License-Identifier: MIT
"""Fused arm networks (``h9.pt``, ``d4.pt``) and their online score-hysteresis filter.

A fused network predicts Hydra's 18 dense maps and the arm curves in one pass (no recurrent tracer). See
``docs/fused-arm-models.md``.
"""
from deepstarnoodles.fused_arms.hysteresis import ArmHysteresis, HysteresisArm, HysteresisConfig
from deepstarnoodles.fused_arms.predictor import (
    CHECKPOINT_FORMAT,
    FusedArmFrame,
    FusedArmPredictor,
    load_fused_checkpoint,
)

__all__ = [
    "ArmHysteresis",
    "CHECKPOINT_FORMAT",
    "FusedArmFrame",
    "FusedArmPredictor",
    "HysteresisArm",
    "HysteresisConfig",
    "load_fused_checkpoint",
]
