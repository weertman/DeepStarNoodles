# Copyright (c) 2026 Weertman
# SPDX-License-Identifier: MIT
"""Run a released fused arm network (``h9.pt`` or ``d4.pt``) on 512 x 512 star crops.

    predictor = FusedArmPredictor("MODELS/fused/h9.pt", device="cuda")
    frames = predictor.predict(list_of_rgb_crops)          # one FusedArmFrame per crop
    arms = frames[0].arms()                                 # kept arms, base -> tip, crop pixels

Each ``FusedArmFrame`` holds every proposal (curves, keep scores, the one-sided curve distances the built-in duplicate
suppression uses), the per-frame keep decision, an 8-D identity per proposal, and optionally the 18 activated dense maps
in Hydra's layout at the crop resolution, so the video tools can use a fused network wherever they use Hydra + tracer.
"""
from __future__ import annotations

import hashlib
import pickle
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from deepstarnoodles.fused_arms.net import S, FusedArmArch, FusedArmNet, bspline_basis, sample
from deepstarnoodles.paths import DEFAULT_DINOV3_REPO

CHECKPOINT_FORMAT = "deepstarnoodles-fused-arms/1"


@dataclass
class FusedArmCheckpoint:
    name: str
    arch: FusedArmArch
    state_dict: dict
    inference: dict
    hysteresis: dict | None = None
    provenance: dict = field(default_factory=dict)


def load_fused_checkpoint(path: str | Path, *, allow_pickle: bool = False) -> FusedArmCheckpoint:
    """Read a released checkpoint (``format == CHECKPOINT_FORMAT``) or a training-run checkpoint (``model`` + ``args``).

    Files are read with ``torch.load(weights_only=True)``; the released checkpoints need nothing else. A training
    checkpoint that holds other Python objects is unpickled in full only with ``allow_pickle=True``: pass it only for
    files you trust."""
    try:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        if not allow_pickle:
            raise ValueError(
                f"{path} holds Python objects besides tensors; pass allow_pickle=True only if you trust the file"
            ) from exc
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"{path} is not a fused arm checkpoint")
    if ckpt.get("format") == CHECKPOINT_FORMAT:
        return FusedArmCheckpoint(
            name=str(ckpt["name"]),
            arch=FusedArmArch(**ckpt["arch"]),
            state_dict=ckpt["model"],
            inference=dict(ckpt["inference"]),
            hysteresis=dict(ckpt["hysteresis"]) if ckpt.get("hysteresis") else None,
            provenance=dict(ckpt.get("provenance") or {}),
        )
    if "model" in ckpt and "args" in ckpt:
        return FusedArmCheckpoint(
            name=Path(path).stem,
            arch=FusedArmArch.from_training_args(ckpt["args"]),
            state_dict=ckpt["model"],
            inference={"tau": 0.3, "nms": 5.0},
        )
    raise ValueError(f"{path} is not a fused arm checkpoint")


def preprocess_crops(crops_rgb: Sequence[np.ndarray] | np.ndarray, size: int = S) -> torch.Tensor:
    """Equally sized RGB uint8 crops -> (B,3,size,size) uint8 tensor; crops of another size are resized bilinearly, as
    ``HydraPredictor.preprocess_batch`` does. ``FusedArmPredictor.predict_tensor`` scales to [0, 1] on its device:
    the released thresholds were chosen with that exact arithmetic, and dividing on the CPU instead changes the last bit
    of some inputs, which bf16 inference can turn into a different keep decision for a near-threshold arm."""
    if isinstance(crops_rgb, np.ndarray) and crops_rgb.ndim == 3:
        crops = [crops_rgb]
    else:
        crops = list(crops_rgb)
    if not crops:
        raise ValueError("at least one crop is required")
    arrays = []
    for crop in crops:
        if crop.ndim != 3 or crop.shape[2] != 3:
            raise ValueError("each crop must be HxWx3 RGB")
        if crop.shape[:2] != (size, size):
            crop = np.asarray(Image.fromarray(crop, mode="RGB").resize((size, size), Image.Resampling.BILINEAR))
        arrays.append(np.asarray(crop, dtype=np.uint8))
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)


def activate_dense(raw18: torch.Tensor) -> torch.Tensor:
    """Hydra's activated layout: sigmoid support / centreline, tanh dx / dy, sigmoid progress, landmarks, base and tip,
    raw 8-D embedding."""
    return torch.cat(
        [torch.sigmoid(raw18[:, 0:2]), torch.tanh(raw18[:, 2:4]), torch.sigmoid(raw18[:, 4:10]), raw18[:, 10:18]], 1
    )


@dataclass
class FusedArmFrame:
    """Network output for one crop. Coordinates are crop pixels of the 512 x 512 model input; curves run base -> tip."""

    curves: np.ndarray            # (K, npts, 2) float32, every proposal
    scores: np.ndarray            # (K,) keep probability
    keep: np.ndarray              # (K,) bool: score >= tau, then greedy duplicate suppression
    curve_distance: np.ndarray    # (K, K) one-sided mean nearest-neighbour distance from curve i to curve j (32 points)
    identity: np.ndarray          # (K, 8) mean arm-identity embedding along each curve
    activated: np.ndarray | None = None   # (18, 512, 512) float32, Hydra's activated layout

    def arms(self, indices: Sequence[int] | np.ndarray | None = None) -> list[dict]:
        """Arm records in the format of the Noodle Tracer (``polyline`` base -> tip, ``identity``) plus ``score`` and
        ``proposal``; ``indices`` defaults to the network's own keep decision."""
        if indices is None:
            indices = np.flatnonzero(self.keep)
        return [
            {
                "polyline": self.curves[k].astype(np.float32),
                "identity": self.identity[k].astype(np.float32),
                "score": float(self.scores[k]),
                "proposal": int(k),
            }
            for k in indices
        ]


def greedy_curve_nms(scores: torch.Tensor, keep: torch.Tensor, one_sided: torch.Tensor, radius: float) -> torch.Tensor:
    """The fused network's built-in duplicate suppression, batched: curves in score order; a kept curve suppresses every
    later kept curve whose symmetric distance 0.5 (d_ij + d_ji) is at most ``radius`` px."""
    N, K = scores.shape
    close = (0.5 * (one_sided + one_sided.transpose(1, 2))) <= radius
    order = torch.argsort(scores.masked_fill(~keep, -1), 1, descending=True)
    close = torch.gather(torch.gather(close, 1, order[:, :, None].expand(-1, -1, K)), 2, order[:, None, :].expand(-1, K, -1))
    ks = torch.gather(keep, 1, order)
    for i in range(K):
        sup = close[:, i] & ks[:, i : i + 1]
        sup[:, : i + 1] = False
        ks = ks & ~sup
    return torch.zeros_like(keep).scatter(1, order, ks)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class FusedArmPredictor:
    """Load a fused arm checkpoint and run it on crops.

    ``tau`` (keep threshold) and ``nms`` (duplicate-suppression radius, px) default to the values stored in the
    checkpoint, which were chosen on the validation split. ``amp`` is ``"bf16"``, ``"fp16"`` or ``None``; mixed
    precision is used on CUDA only.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        device: str | torch.device = "cuda",
        *,
        tau: float | None = None,
        nms: float | None = None,
        amp: str | None = "bf16",
        channels_last: bool = True,
        npts: int = 100,
        dinov3_repo: str | Path = DEFAULT_DINOV3_REPO,
        allow_pickle: bool = False,
    ):
        self.checkpoint_path = Path(checkpoint)
        ck = load_fused_checkpoint(self.checkpoint_path, allow_pickle=allow_pickle)
        self.name = ck.name
        self.arch = ck.arch
        self.hysteresis_defaults = ck.hysteresis
        self.provenance = ck.provenance
        self.device = torch.device(device)
        self.net = FusedArmNet(ck.arch, dinov3_repo=dinov3_repo)
        self.net.load_state_dict(ck.state_dict, strict=True)
        self.net.to(self.device).eval()
        self.channels_last = bool(channels_last)
        if self.channels_last:
            self.net = self.net.to(memory_format=torch.channels_last)
        self.tau = float(ck.inference.get("tau", 0.3) if tau is None else tau)
        self.nms = float(ck.inference.get("nms", 5.0) if nms is None else nms)
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp) if self.device.type == "cuda" else None
        self.basis_out = torch.from_numpy(bspline_basis(npts)).to(self.device)
        self.basis32 = torch.from_numpy(bspline_basis(32)).to(self.device)
        self.image_size = S

    @property
    def num_proposals(self) -> int:
        return self.net.K + self.net.Ktip

    @torch.no_grad()
    def predict_tensor(self, x: torch.Tensor, *, return_maps: bool = True) -> list[FusedArmFrame]:
        """x (B,3,512,512), uint8 or float in [0, 1] -> one ``FusedArmFrame`` per image."""
        x = x.to(self.device)
        if x.dtype == torch.uint8:
            x = x.float().div_(255)
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(self.device.type, dtype=self.dtype or torch.float32, enabled=self.dtype is not None):
            raw18, _, ctrl, scores = self.net.infer(x)
        N, K = scores.shape
        keep = scores >= self.tau
        p32 = torch.einsum("pm,nkmc->nkpc", self.basis32, ctrl)
        D = torch.cdist(p32.reshape(N, K * 32, 2), p32.reshape(N, K * 32, 2)).reshape(N, K, 32, K, 32)
        one_sided = D.min(4).values.mean(2)
        if self.nms > 0:
            keep = greedy_curve_nms(scores, keep, one_sided, self.nms)
        curves = torch.einsum("pm,nkmc->nkpc", self.basis_out, ctrl)
        raw18 = raw18.float()
        identity = sample(raw18[:, 10:18], curves).mean(2)
        activated = None
        if return_maps:
            # as Hydra: logits upsampled to the crop resolution, then activated
            activated = activate_dense(F.interpolate(raw18, size=(S, S), mode="bilinear", align_corners=False)).cpu().numpy()
        curves_np, scores_np, keep_np = curves.cpu().numpy(), scores.cpu().numpy(), keep.cpu().numpy()
        dist_np, ident_np = one_sided.cpu().numpy(), identity.cpu().numpy()
        return [
            FusedArmFrame(
                curves=curves_np[n],
                scores=scores_np[n],
                keep=keep_np[n],
                curve_distance=dist_np[n],
                identity=ident_np[n],
                activated=None if activated is None else activated[n],
            )
            for n in range(N)
        ]

    def predict(self, crops_rgb: Sequence[np.ndarray] | np.ndarray, *, return_maps: bool = True) -> list[FusedArmFrame]:
        """RGB uint8 crops (any equal size; resized to 512) -> one ``FusedArmFrame`` per crop."""
        return self.predict_tensor(preprocess_crops(crops_rgb, S), return_maps=return_maps)

    def polylines(self, crops_rgb: Sequence[np.ndarray] | np.ndarray) -> list[list[np.ndarray]]:
        """Kept arms only, as lists of (npts, 2) arrays (the evaluation harness interface)."""
        return [[f.curves[k] for k in np.flatnonzero(f.keep)] for f in self.predict(crops_rgb, return_maps=False)]
