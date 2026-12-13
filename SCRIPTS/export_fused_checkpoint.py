#!/usr/bin/env python3
# Copyright (c) 2026 Weertman
# SPDX-License-Identifier: MIT
"""Write a fused-arm training checkpoint in the released format (``deepstarnoodles-fused-arms/1``).

The released file holds only tensors and plain values, so it loads with ``torch.load(weights_only=True)``: the
architecture, the state dict (fp32, unchanged), the inference settings chosen on the validation split, optional
score-hysteresis defaults, and provenance. Path-valued training options are reduced to file names.

    python SCRIPTS/export_fused_checkpoint.py --source runs/h9/ep016.pt --name h9 --tau 0.31 --hysteresis \\
        --output MODELS/fused/h9.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "CORE"))

from deepstarnoodles.fused_arms.hysteresis import HysteresisConfig  # noqa: E402
from deepstarnoodles.fused_arms.net import FusedArmArch, FusedArmNet  # noqa: E402
from deepstarnoodles.fused_arms.predictor import CHECKPOINT_FORMAT, file_sha256, load_fused_checkpoint  # noqa: E402


def plain_training_options(args: dict) -> dict:
    """Training options as plain values; anything path-like is reduced to its file name."""
    out = {}
    for key, value in sorted(args.items()):
        if isinstance(value, str) and ("/" in value or "\\" in value):
            value = Path(value).name
        if value is None or isinstance(value, (bool, int, float, str)):
            out[key] = value
        elif isinstance(value, (list, tuple)) and all(isinstance(v, (bool, int, float, str)) for v in value):
            out[key] = list(value)
        else:
            out[key] = repr(value)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="training checkpoint ({'model', 'args', ...})")
    parser.add_argument("--name", required=True)
    parser.add_argument("--tau", type=float, required=True, help="keep threshold chosen on the validation split")
    parser.add_argument("--nms", type=float, default=5.0, help="duplicate-suppression radius (px)")
    parser.add_argument("--hysteresis", action="store_true", help="store the default score-hysteresis settings")
    parser.add_argument("--provenance-json", type=Path, help="extra provenance fields (a JSON object)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-pickle", action="store_true", help="the source needs full unpickling (trusted file)")
    args = parser.parse_args()

    raw = torch.load(str(args.source), map_location="cpu", weights_only=not args.allow_pickle)
    training = raw["args"] if isinstance(raw["args"], dict) else vars(raw["args"])
    arch = FusedArmArch.from_training_args(training)
    state = {k: v.detach().clone().contiguous() for k, v in raw["model"].items()}
    FusedArmNet(arch).load_state_dict(state, strict=True)  # the package must rebuild it exactly

    hysteresis = None
    if args.hysteresis:
        hysteresis = asdict(HysteresisConfig.for_threshold(args.tau))
    provenance = {
        "source_file": args.source.name,
        "source_sha256": file_sha256(args.source),
        "epoch": raw.get("epoch"),
        "training_options": plain_training_options(training),
    }
    if args.provenance_json:
        provenance.update(json.loads(args.provenance_json.read_text()))
    release = {
        "format": CHECKPOINT_FORMAT,
        "name": args.name,
        "arch": asdict(arch),
        "model": state,
        "inference": {"tau": args.tau, "nms": args.nms, "npts": 100, "amp": "bf16", "image_size": 512},
        "hysteresis": hysteresis,
        "provenance": provenance,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(release, args.output)

    check = load_fused_checkpoint(args.output)  # weights_only=True
    assert check.arch == arch and check.inference["tau"] == args.tau
    assert all(torch.equal(check.state_dict[k], v) for k, v in state.items())
    print(f"wrote {args.output} ({args.output.stat().st_size} bytes) sha256 {file_sha256(args.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
