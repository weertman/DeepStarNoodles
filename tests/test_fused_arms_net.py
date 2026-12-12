# Copyright (c) 2026 Weertman
# SPDX-License-Identifier: MIT
"""Fused arm network: building blocks, a randomly initialised YOLO26s variant on the CPU, the released file format."""
from __future__ import annotations

import argparse
import sys
from dataclasses import asdict

import numpy as np
import pytest
import torch

pytest.importorskip("ultralytics")

from deepstarnoodles.decode import activate_logits  # noqa: E402
from deepstarnoodles.fused_arms import CHECKPOINT_FORMAT, FusedArmPredictor, load_fused_checkpoint  # noqa: E402
from deepstarnoodles.fused_arms.hysteresis import nms_keep  # noqa: E402
from deepstarnoodles.fused_arms.net import FusedArmArch, FusedArmNet, bspline_basis  # noqa: E402
from deepstarnoodles.fused_arms.predictor import activate_dense, greedy_curve_nms  # noqa: E402

ARCH = FusedArmArch(trunk="yolo")
TRAINING_ARGS = {
    "trunk": "yolo", "c4": ARCH.c4, "hidden": ARCH.hidden, "iters": ARCH.iters, "K": ARCH.K, "Ktip": ARCH.Ktip,
    "insize": ARCH.insize, "score_final": 1, "ext": 0, "aux_o2m": 0, "evid": 0, "score_act": 0, "s2heads": 0,
    "trunk_w": "", "seed": 1, "out": "/somewhere/runs/test",
}


@pytest.fixture(scope="module")
def state_dict():
    torch.manual_seed(0)
    return FusedArmNet(ARCH).state_dict()


def test_bspline_basis_is_a_clamped_partition_of_unity():
    B = bspline_basis(100)
    assert B.shape == (100, 10)
    np.testing.assert_allclose(B.sum(1), 1.0, atol=1e-5)
    assert B[0, 0] == pytest.approx(1.0) and B[-1, -1] == pytest.approx(1.0, abs=1e-6)


def test_greedy_curve_nms_matches_the_cpu_replica():
    g = torch.Generator().manual_seed(3)
    scores = torch.rand(4, 40, generator=g)
    one_sided = torch.rand(4, 40, 40, generator=g) * 12
    keep = scores >= 0.3
    batched = greedy_curve_nms(scores, keep, one_sided, 5.0)
    for n in range(4):
        cpu = nms_keep(scores[n].double().numpy(), one_sided[n].double().numpy(), 0.3, 5.0)
        assert batched[n].tolist() == cpu.tolist()


def test_dense_maps_use_hydra_activation():
    raw = torch.randn(2, 18, 8, 8)
    act = activate_dense(raw)
    for n in range(2):
        torch.testing.assert_close(act[n, :10], activate_logits(raw[n, :10]))
    torch.testing.assert_close(act[:, 10:], raw[:, 10:])


def test_yolo_variant_forward_shapes(state_dict):
    net = FusedArmNet(ARCH).eval()
    net.load_state_dict(state_dict)
    with torch.no_grad():
        raw18, anchor, ctrl, score = net.infer(torch.rand(1, 3, 512, 512))
    assert raw18.shape == (1, 18, ARCH.insize // 4, ARCH.insize // 4)  # stride 4 of the internal 640 px input
    assert ctrl.shape == (1, ARCH.K + ARCH.Ktip, 10, 2)
    assert score.shape == (1, ARCH.K + ARCH.Ktip) and bool(((score >= 0) & (score <= 1)).all())


def test_export_and_predict_round_trip(state_dict, tmp_path, monkeypatch):
    import export_fused_checkpoint

    source = tmp_path / "train.pt"
    torch.save({"model": state_dict, "args": TRAINING_ARGS, "epoch": 3}, source)
    released = tmp_path / "fused" / "tiny.pt"
    monkeypatch.setattr(sys, "argv", [
        "export_fused_checkpoint.py", "--source", str(source), "--name", "tiny", "--tau", "0.3", "--hysteresis",
        "--output", str(released),
    ])
    assert export_fused_checkpoint.main() == 0

    raw = torch.load(released, map_location="cpu", weights_only=True)  # tensors and plain values only
    assert raw["format"] == CHECKPOINT_FORMAT and raw["arch"] == asdict(ARCH)
    assert raw["provenance"]["training_options"]["out"] == "test" and raw["provenance"]["epoch"] == 3
    assert raw["hysteresis"]["tau_keep"] == 0.3

    predictor = FusedArmPredictor(released, device="cpu")
    assert predictor.tau == 0.3 and predictor.hysteresis_defaults["tau_hi"] == 0.3
    (out,) = predictor.predict(np.zeros((300, 300, 3), np.uint8))
    K = ARCH.K + ARCH.Ktip
    assert out.curves.shape == (K, 100, 2) and out.scores.shape == (K,) and out.keep.dtype == bool
    assert out.curve_distance.shape == (K, K) and out.identity.shape == (K, 8)
    assert out.activated.shape == (18, 512, 512)
    arms = out.arms()
    assert len(arms) == int(out.keep.sum())
    assert all(a["polyline"].shape == (100, 2) and a["identity"].shape == (8,) for a in arms)


def test_checkpoints_with_python_objects_need_explicit_trust(state_dict, tmp_path):
    path = tmp_path / "pickled.pt"
    torch.save({"model": state_dict, "args": argparse.Namespace(**TRAINING_ARGS)}, path)
    with pytest.raises(ValueError, match="allow_pickle"):
        load_fused_checkpoint(path)
    assert load_fused_checkpoint(path, allow_pickle=True).arch == ARCH
