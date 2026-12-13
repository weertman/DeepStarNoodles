#!/usr/bin/env python3
# Copyright (c) 2026 Weertman
# SPDX-License-Identifier: MIT
"""Train the spatial, flexible-action Noodle Tracer."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO = Path("$DSN_REPO")  # stage2 copy: repo root for data paths
CORE = Path("$CAMPAIGN/core_snapshot")  # stage2 copy: frozen code
if str(CORE) not in sys.path:
    sys.path.insert(0, str(CORE))

sys.path.insert(0, str(Path(__file__).resolve().parent))  # C_mutual
import mutual  # noqa: E402
from deepstarnoodles.evaluate_decode import match_arms
from deepstarnoodles.noodle_tracer_cache import (
    FrozenOutputDataset,
    OutputAugment,
    channel_statistics,
    collate_frozen_outputs,
    validate_cache_manifest,
)
from deepstarnoodles.noodle_tracer import (
    NoodleTraceParams,
    NoodleTracer,
    TraceState,
    extract_centered_patches,
    load_noodle_tracer_checkpoint,
    save_noodle_tracer_checkpoint,
    trace_arms_noodle,
)
from deepstarnoodles.noodle_tracer_data import (
    NoodleTeacherTrajectories,
    build_noodle_teacher_trajectories,
    projection_lookahead_targets,
)


DEFAULT_STUDY = REPO / "RUNS/noodle_tracer_sleepy18"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--validation-study-root", type=Path,
                        help="Use a separate fixed validation cohort and cache.")
    parser.add_argument("--repeated-train-cache", action="store_true",
                        help="Train on a generation with several augmented draws of every image.")
    parser.add_argument("--train-source-cohort", choices=("all", "sleepy"), default="all",
                        help="filter verified training cache rows; validation and normalization stay fixed")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=20260807)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument(
        "--steps-per-epoch",
        type=int,
        help="Run this many successful optimizer updates per epoch, cycling the loader as needed.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument(
        "--lr-decay-epochs",
        type=int,
        default=24,
        help="Fixed LR schedule horizon, independent of the run stopping epoch.",
    )
    parser.add_argument("--lookahead-px", type=float, default=8.0)
    parser.add_argument("--min-step-px", type=float, default=0.5)
    parser.add_argument("--max-step-px", type=float, default=6.0)
    parser.add_argument("--terminate-radius-px", type=float, default=4.0)
    parser.add_argument("--lost-radius-px", type=float, default=16.0)
    parser.add_argument("--tip-match-radius", type=float, default=12.0)
    parser.add_argument("--ambiguous-negative-radius", type=float, default=20.0)
    parser.add_argument("--position-noise", type=float, default=2.0)
    parser.add_argument("--lost-example-p", type=float, default=0.10)
    parser.add_argument("--rollout-probability", type=float, default=0.30)
    parser.add_argument("--rollout-ramp-epochs", type=int, default=12)
    parser.add_argument("--rollout-from-start", action="store_true",
                        help="stage2 copy: use --rollout-probability from epoch 1 (fine-tuning a tracer that "
                             "already finished its ramp); the stock ramp always gives epoch 1 no rollouts.")
    parser.add_argument("--rollout-chunk-steps", type=int, default=16)
    parser.add_argument("--mask-drop", type=float, default=0.25, help="C_mutual: per-crop drop prob of each other arm")
    parser.add_argument("--mask-empty", type=float, default=0.15, help="C_mutual: per-crop prob of an empty mask")
    parser.add_argument("--mask-width", type=int, default=5, help="C_mutual: band width of rasterised arms (px)")
    parser.add_argument("--repel-weight", type=float, default=0.0, help="C_mutual: weight of -log(1-0.9 mask) at the predicted step")
    parser.add_argument("--train-only-mask", action="store_true", help="C_mutual: freeze all published weights")
    parser.add_argument("--mask-lr-mult", type=float, default=10.0, help="C_mutual: LR multiplier of the mask conv")
    parser.add_argument("--max-policy-steps", type=int, default=96)
    parser.add_argument("--action-weight", type=float, default=1.0)
    parser.add_argument("--state-weight", type=float, default=1.0)
    parser.add_argument("--support-weight", type=float, default=0.0)
    parser.add_argument("--endpoint-weight", type=float, default=0.0)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--rgb-features", action=argparse.BooleanOptionalAction, default=True,
                        help="Use RGB features; --no-rgb-features persists the ablation for decoding.")
    parser.add_argument("--embedding-features", action=argparse.BooleanOptionalAction, default=True,
                        help="Use embedding channels/conditioning and identity postprocessing.")
    parser.add_argument("--reset-recurrent-state", action=argparse.BooleanOptionalAction, default=False,
                        help="Reset state before both attention and GRU at every training/decoding step.")
    parser.add_argument("--dense-patch-size", type=int, default=33)
    parser.add_argument(
        "--context-mode",
        choices=("single", "multiscale_dilated"),
        default="single",
    )
    parser.add_argument("--context-dilation", type=int, default=2)
    parser.add_argument("--pretrained-rgb", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--freeze-rgb", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--rgb-unfreeze-scope",
        choices=("coarse", "all"),
        default="coarse",
    )
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--extend-lr-decay-on-resume",
        action="store_true",
        help="Permit a longer LR schedule when resuming within the unchanged warmup phase.",
    )
    parser.add_argument(
        "--override-schedule-on-resume",
        action="store_true",
        help="Permit a resumed run to change only --lr, --min-lr, --lr-decay-epochs and "
             "--warmup-epochs (epochs stay absolute); the change is recorded in the checkpoint.",
    )
    parser.add_argument(
        "--relocate-resume-paths",
        action="store_true",
        help="Permit a resumed run whose study, validation, and normalization paths moved "
             "to another machine; dense normalization values must still match exactly.",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        help="Warm-start model weights without restoring optimizer/RNG state.",
    )
    parser.add_argument(
        "--normalization-json",
        type=Path,
        help="Explicit shared dense mean/std JSON; overrides buffers in warm-start checkpoints.",
    )
    parser.add_argument("--rgb-lr-multiplier", type=float, default=0.1)
    parser.add_argument("--max-train-images", type=int)
    parser.add_argument("--max-val-images", type=int)
    return parser.parse_args()


SCHEDULE_SIGNATURE_KEYS = ("lr", "min_lr", "lr_decay_epochs", "warmup_epochs")
RELOCATABLE_SIGNATURE_PATHS = (
    "study_root", "validation_study_root", "normalization_json",
)
MODEL_CONTROL_DEFAULTS = {
    "rgb_features": True,
    "embedding_features": True,
    "reset_recurrent_state": False,
}


def validate_normalization_source(normalization: dict, checkpoint_sha256: str) -> None:
    """Reject known wrong-Hydra or non-training statistics before a fit starts."""
    if normalization.get("source_split", "train") != "train":
        raise ValueError("normalization must be computed from training pixels")
    source = normalization.get("frozen_checkpoint_sha256")
    if source is not None and source != checkpoint_sha256:
        raise ValueError("normalization belongs to a different frozen Hydra checkpoint")


def validate_model_options(model: NoodleTracer, args: argparse.Namespace) -> None:
    for name in ("hidden_size", *MODEL_CONTROL_DEFAULTS):
        if getattr(model, name) != getattr(args, name):
            raise ValueError(f"checkpoint model option {name} differs from requested arguments")


def training_signature(args: argparse.Namespace) -> dict[str, Any]:
    excluded = {"epochs", "out_dir", "resume", "device", "init_checkpoint",
                "extend_lr_decay_on_resume", "relocate_resume_paths",
                "override_schedule_on_resume"}
    return {
        key: value
        for key, value in vars(args).items()
        if key not in excluded
    }


def capture_rng_state(
    loader_generator: torch.Generator,
    scaler: torch.amp.GradScaler | None,
) -> dict[str, Any]:
    return {
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "loader_generator": loader_generator.get_state(),
        "scaler": scaler.state_dict() if scaler is not None else None,
    }


def restore_rng_state(
    state: dict[str, Any],
    loader_generator: torch.Generator,
    scaler: torch.amp.GradScaler | None,
) -> None:
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"])
    if state.get("cuda_rng") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    loader_generator.set_state(state["loader_generator"])
    if scaler is not None and state.get("scaler") is not None:
        scaler.load_state_dict(state["scaler"])


def rollout_probability(epoch: int, maximum: float, ramp_epochs: int) -> float:
    fraction = min(max(epoch - 1, 0) / max(ramp_epochs - 1, 1), 1.0)
    return float(maximum) * fraction


def learning_rate_scale(
    epoch: int,
    *,
    epochs: int,
    warmup_epochs: int,
    minimum_ratio: float,
) -> float:
    if epoch <= warmup_epochs:
        return max(epoch / max(warmup_epochs, 1), 1e-3)
    progress = (epoch - warmup_epochs) / max(epochs - warmup_epochs, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return minimum_ratio + (1.0 - minimum_ratio) * cosine


def _move_teachers(
    teachers: NoodleTeacherTrajectories,
    device: torch.device,
) -> NoodleTeacherTrajectories:
    return NoodleTeacherTrajectories(
        image_indices=teachers.image_indices.to(device),
        seed_positions=teachers.seed_positions.to(device),
        seed_embeddings=teachers.seed_embeddings.to(device),
        paths=teachers.paths.to(device),
        path_valid=teachers.path_valid.to(device),
        valid_seed=teachers.valid_seed.to(device),
        matched_arms=teachers.matched_arms,
        false_tips=teachers.false_tips,
        ignored_tips=teachers.ignored_tips,
    )


def _initial_training_positions(
    teachers: NoodleTeacherTrajectories,
    *,
    position_noise: float,
    lost_example_p: float,
) -> torch.Tensor:
    positions = teachers.seed_positions.clone()
    if position_noise > 0:
        positions[teachers.valid_seed] += (
            torch.randn_like(positions[teachers.valid_seed]) * position_noise
        )
    if lost_example_p > 0 and bool(teachers.valid_seed.any()):
        selected = (
            torch.rand(len(positions), device=positions.device) < lost_example_p
        ) & teachers.valid_seed
        if bool(selected.any()):
            angle = torch.rand(int(selected.sum()), device=positions.device) * (2 * math.pi)
            radius = 20.0 + torch.rand_like(angle) * 8.0
            positions[selected] += torch.stack(
                (torch.cos(angle) * radius, torch.sin(angle) * radius),
                dim=1,
            )
    return positions


def _mutual_teacher_masks(batch, teachers, hw, device, args, training):
    """C_mutual: per-walker mask = union of the crop's GT arms except the walker's own matched arm."""
    H, W = int(hw[0]), int(hw[1])
    count = len(teachers.seed_positions)
    out = torch.zeros((count, H, W), dtype=torch.float16, device=device)
    img = teachers.image_indices.cpu().numpy(); paths = teachers.paths.cpu().numpy()
    pv = teachers.path_valid.cpu().numpy(); vs = teachers.valid_seed.cpu().numpy()
    for b, arms in enumerate(batch["arms"]):
        gt = [np.asarray(a, dtype=np.float32) for a in arms if len(a) >= 2]
        walkers = np.nonzero(img == b)[0]
        if not gt or not len(walkers):
            continue
        if training and random.random() < args.mask_empty:
            continue
        keep = np.ones(len(gt), bool)
        if training and args.mask_drop > 0:
            keep = np.random.random(len(gt)) >= args.mask_drop
        own = np.full(len(walkers), -1)
        for k, t in enumerate(walkers):
            if not vs[t]:
                continue
            p = paths[t][pv[t]][::-1]  # base -> tip, == gt[arm]
            for a, g in enumerate(gt):
                if len(g) == len(p) and np.allclose(g, p):
                    own[k] = a; break
        inc = np.repeat(keep[None], len(walkers), 0)
        for k in range(len(walkers)):
            if own[k] >= 0:
                inc[k, own[k]] = False
        M = mutual.rasterize_arms(gt, H, W, device, width_px=args.mask_width)
        out[torch.as_tensor(walkers, device=device)] = mutual.walker_masks(M, torch.as_tensor(inc, device=device))
    return out


def train_or_score_batch(
    model: NoodleTracer,
    batch: dict[str, Any],
    *,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
    amp: bool,
    args: argparse.Namespace,
    rollout_p: float,
) -> dict[str, float]:
    training = optimizer is not None
    raw = batch["raw"][:, :model.dense_channels].to(device, non_blocking=True)
    image = batch["image"].to(device, non_blocking=True)
    teachers = build_noodle_teacher_trajectories(
        batch["raw"],
        batch["arms"],
        embedding_dim=model.embedding_dim,
        match_radius=args.tip_match_radius,
        ambiguous_negative_radius=args.ambiguous_negative_radius,
    )
    if len(teachers.seed_positions) == 0:
        return {
            "loss": 0.0,
            "action_loss": 0.0,
            "state_loss": 0.0,
            "support_loss": 0.0,
            "endpoint_loss": 0.0,
            "states": 0.0,
            "matched_arms": 0.0,
            "false_tips": 0.0,
            "ignored_tips": float(teachers.ignored_tips),
            "optimizer_steps": 0.0,
        }
    teachers = _move_teachers(teachers, device)
    count = len(teachers.seed_positions)
    walker_mask = _mutual_teacher_masks(batch, teachers, raw.shape[-2:], device, args, training)
    positions = _initial_training_positions(
        teachers,
        position_noise=args.position_noise if training else 0.0,
        lost_example_p=args.lost_example_p if training else 0.0,
    )
    hidden = model.initial_state(count, device=device)
    previous = torch.zeros((count, 2), device=device)
    active = torch.ones(count, dtype=torch.bool, device=device)
    trajectory_indices = torch.arange(count, device=device)
    pyramid = model.encode_rgb(image)
    action_sum = raw.new_zeros(())
    state_sum = raw.new_zeros(())
    support_sum = raw.new_zeros(())
    repel_sum = raw.new_zeros(())
    endpoint_sum = raw.new_zeros(())
    action_count = 0
    state_count = 0
    support_count = 0
    endpoint_count = 0
    class_weight = raw.new_tensor([2.0, 1.0, 2.0, 2.0])
    rollout_mask = torch.zeros(count, dtype=torch.bool, device=device)
    amp_enabled = bool(amp and device.type == "cuda")

    for step in range(args.max_policy_steps):
        live = torch.nonzero(active, as_tuple=False).flatten()
        if not len(live):
            break
        if training and step % args.rollout_chunk_steps == 0:
            rollout_mask[live] = torch.rand(len(live), device=device) < rollout_p
        centres = positions[live]
        targets = projection_lookahead_targets(
            centres,
            teachers,
            trajectory_indices[live],
            lookahead_px=args.lookahead_px,
            max_step_px=args.max_step_px,
            terminate_radius_px=args.terminate_radius_px,
            lost_radius_px=args.lost_radius_px,
        )
        dense_patches = model.sample_dense(
            raw,
            centres,
            teachers.image_indices[live],
        )
        rgb_fine, rgb_coarse = model.sample_rgb(
            pyramid,
            centres,
            teachers.image_indices[live],
        )
        mutual.set_mask(model, mutual._patches(walker_mask, centres, trajectory_indices[live], model.dense_patch_size))
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            displacement, state_logits, next_hidden = model.forward_step(
                dense_patches,
                rgb_fine,
                rgb_coarse,
                previous[live],
                teachers.seed_embeddings[live],
                hidden[live],
            )
            state_sum = state_sum + F.cross_entropy(
                state_logits,
                targets.state,
                weight=class_weight,
                reduction="sum",
            )
            state_count += len(live)
            continuing = targets.state == int(TraceState.CONTINUE)
            if bool(continuing.any()):
                predicted = displacement[continuing]
                expected = targets.displacement[continuing]
                action_sum = action_sum + F.smooth_l1_loss(
                    predicted,
                    expected,
                    reduction="sum",
                    beta=1.0,
                )
                predicted_direction = F.normalize(predicted, dim=1, eps=1e-6)
                expected_direction = F.normalize(expected, dim=1, eps=1e-6)
                action_sum = action_sum + (
                    1.0 - (predicted_direction * expected_direction).sum(dim=1)
                ).sum()
                action_count += int(continuing.sum())
                predicted_next = centres[continuing] + predicted
                support = torch.sigmoid(raw[:, 0])
                support_values = extract_centered_patches(
                    support[:, None],
                    predicted_next,
                    teachers.image_indices[live][continuing],
                    1,
                )[:, 0, 0, 0]
                support_sum = support_sum + (
                    -torch.log(support_values.clamp_min(1e-5))
                ).sum()
                support_count += int(continuing.sum())
                if args.repel_weight > 0:   # C_mutual: do not step onto arms other walkers own
                    wid = trajectory_indices[live][continuing]
                    m_pred = mutual._patches(walker_mask, predicted_next, wid, 1)[:, 0, 0, 0]
                    with torch.no_grad():
                        m_tgt = mutual._patches(walker_mask, centres[continuing] + expected.float(), wid, 1)[:, 0, 0, 0]
                    free = (m_tgt < 0.5).float()
                    repel_sum = repel_sum + (-torch.log((1.0 - 0.9 * m_pred).clamp_min(1e-4)) * free).sum()
            terminating_base = targets.state == int(TraceState.TERMINATE_BASE)
            if bool(terminating_base.any()):
                trajectory_ids = trajectory_indices[live][terminating_base]
                base_targets = torch.stack(
                    [
                        teachers.paths[index, teachers.path_valid[index]][-1]
                        for index in trajectory_ids
                    ]
                )
                endpoint_sum = endpoint_sum + F.smooth_l1_loss(
                    centres[terminating_base],
                    base_targets,
                    reduction="sum",
                    beta=1.0,
                )
                endpoint_count += int(terminating_base.sum())
        next_hidden_all = hidden.clone()
        next_hidden_all[live] = next_hidden.float()
        hidden = next_hidden_all
        next_positions = centres + targets.displacement
        if training:
            use_rollout = rollout_mask[live] & continuing
            next_positions[use_rollout] = (
                centres[use_rollout] + displacement[use_rollout].float()
            )
        positions_all = positions.clone()
        positions_all[live] = next_positions
        positions = positions_all
        previous_all = previous.clone()
        previous_all[live] = torch.where(
            (training and rollout_mask[live]).unsqueeze(1)
            if training
            else torch.zeros((len(live), 1), dtype=torch.bool, device=device),
            displacement.float(),
            targets.displacement,
        )
        previous = previous_all
        finished = targets.state != int(TraceState.CONTINUE)
        active[live[finished]] = False

    mutual.set_mask(model, None)
    action_loss = action_sum / max(action_count * 2, 1)
    state_loss = state_sum / max(state_count, 1)
    support_loss = support_sum / max(support_count, 1)
    repel_loss = repel_sum / max(support_count, 1)
    endpoint_loss = endpoint_sum / max(endpoint_count * 2, 1)
    loss = (
        args.action_weight * action_loss
        + args.state_weight * state_loss
        + args.support_weight * support_loss
        + args.repel_weight * repel_loss
        + args.endpoint_weight * endpoint_loss
    )
    optimizer_steps = 0.0
    if training:
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None and amp_enabled:
            previous_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer_steps = float(scaler.get_scale() >= previous_scale)
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            optimizer_steps = 1.0
    return {
        "loss": float(loss.detach()),
        "action_loss": float(action_loss.detach()),
        "state_loss": float(state_loss.detach()),
        "support_loss": float(support_loss.detach()),
        "repel_loss": float(repel_loss.detach()),
        "endpoint_loss": float(endpoint_loss.detach()),
        "states": float(state_count),
        "matched_arms": float(teachers.matched_arms),
        "false_tips": float(teachers.false_tips),
        "ignored_tips": float(teachers.ignored_tips),
        "optimizer_steps": optimizer_steps,
    }


def run_loader(
    model: NoodleTracer,
    loader: DataLoader,
    *,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
    args: argparse.Namespace,
    rollout_p: float,
    optimizer_steps: int | None = None,
    progress_path: Path | None = None,
    epoch: int | None = None,
) -> dict[str, float]:
    model.train(optimizer is not None)
    sums: dict[str, float] = {}
    count = 0
    context = torch.enable_grad() if optimizer is not None else torch.no_grad()
    realized_optimizer_steps = 0
    images_seen = 0
    started = time.monotonic()
    with context:
        iterator = iter(loader)
        exhausted_cycles = 0
        while True:
            try:
                batch = next(iterator)
            except StopIteration:
                if optimizer is None or optimizer_steps is None:
                    break
                exhausted_cycles += 1
                if exhausted_cycles > 1 and realized_optimizer_steps == 0:
                    raise RuntimeError("full training loader produced no optimizer updates")
                iterator = iter(loader)
                continue
            result = train_or_score_batch(
                model,
                batch,
                device=device,
                optimizer=optimizer,
                scaler=scaler,
                amp=args.amp,
                args=args,
                rollout_p=rollout_p if optimizer is not None else 0.0,
            )
            for key, value in result.items():
                sums[key] = sums.get(key, 0.0) + value
            count += 1
            images_seen += len(batch["raw"])
            realized_optimizer_steps += int(result.get("optimizer_steps", 0.0))
            if progress_path is not None and (count % 25 == 0 or
                                              (optimizer_steps is None and count == len(loader))):
                progress = {
                    "stage": "training", "epoch": epoch,
                    "images_seen": images_seen,
                    "total_images": len(loader.dataset),
                    "optimizer_steps": realized_optimizer_steps,
                    "target_optimizer_steps": optimizer_steps,
                    "elapsed_seconds": round(time.monotonic() - started, 2),
                }
                if device.type == "cuda":   # stage2 copy: memory instrumentation
                    progress["cuda_max_allocated_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
                    progress["cuda_reserved_gb"] = round(torch.cuda.memory_reserved(device) / 2**30, 2)
                _atomic_json(progress_path, progress)
            if optimizer_steps is not None and realized_optimizer_steps >= optimizer_steps:
                break
    output = {key: value / max(count, 1) for key, value in sums.items()}
    output["optimizer_steps"] = float(realized_optimizer_steps)
    return output


@torch.no_grad()
def free_rollout_metrics(
    model: NoodleTracer,
    dataset: FrozenOutputDataset,
    *,
    params: NoodleTraceParams,
    limit: int | None,
) -> dict[str, float]:
    count = len(dataset) if limit is None else min(limit, len(dataset))
    totals = {"tp": 0, "fp": 0, "fn": 0}
    chamfers: list[float] = []
    base_completion: list[bool] = []
    groups: dict[str, dict[str, int]] = {}
    for index in range(count):
        item = dataset[index]
        arms = trace_arms_noodle(
            item["raw"],
            item["image"],
            model,
            params,
        )
        decoded = [arm["polyline"] for arm in arms]
        gt = [np.asarray(arm, dtype=np.float32) for arm in item["arms"]]
        matched = match_arms(decoded, gt, 8.0)
        for key in totals:
            totals[key] += int(matched[key])
        chamfers.extend(float(value[2]) for value in matched["matches"])
        base_completion.extend(arm.get("stop_reason") == "base" for arm in arms)
        group_id = str(item["record"].get("split_group_id", "unknown"))
        group = groups.setdefault(group_id, {"tp": 0, "fp": 0, "fn": 0})
        for key in group:
            group[key] += int(matched[key])
    precision = totals["tp"] / max(totals["tp"] + totals["fp"], 1)
    recall = totals["tp"] / max(totals["tp"] + totals["fn"], 1)
    group_f1 = []
    for group in groups.values():
        gp = group["tp"] / max(group["tp"] + group["fp"], 1)
        gr = group["tp"] / max(group["tp"] + group["fn"], 1)
        group_f1.append(2 * gp * gr / max(gp + gr, 1e-9))
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-9),
        "group_macro_f1": float(np.mean(group_f1)) if group_f1 else 0.0,
        "tp": float(totals["tp"]),
        "fp": float(totals["fp"]),
        "fn": float(totals["fn"]),
        "chamfer_mean": float(np.mean(chamfers)) if chamfers else math.nan,
        "base_completion_rate": (
            float(np.mean(base_completion)) if base_completion else 0.0
        ),
        "images": float(count),
    }


def _atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    if args.steps_per_epoch is not None and args.steps_per_epoch < 1:
        raise ValueError("--steps-per-epoch must be a positive integer")
    args.study_root = args.study_root.expanduser().resolve()
    args.validation_study_root = (
        args.validation_study_root.expanduser().resolve()
        if args.validation_study_root is not None else args.study_root
    )
    args.out_dir = args.out_dir.expanduser().resolve()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    loader_generator = torch.Generator().manual_seed(args.seed)
    device = torch.device(args.device)
    contract = json.loads(
        (args.study_root / "experiment_contract.json").read_text(encoding="utf-8")
    )
    train_manifest = args.study_root / "cache/train_manifest.json"
    validation_contract = json.loads(
        (args.validation_study_root / "experiment_contract.json").read_text(encoding="utf-8")
    )
    if validation_contract["frozen_checkpoint_sha256"] != contract["frozen_checkpoint_sha256"]:
        raise ValueError("training and validation use different frozen dense checkpoints")
    val_manifest = args.validation_study_root / "cache/validation_manifest.json"
    if args.repeated_train_cache:
        repeated_manifest = json.loads(train_manifest.read_text(encoding="utf-8"))
        source_count = int(contract["splits"]["train"]["records"])
        draws = int(repeated_manifest.get("provenance", {}).get("draws_per_image", 0))
        records = repeated_manifest.get("records", [])
        if draws < 2 or len(records) != source_count * draws:
            raise ValueError("repeated training cache does not cover complete augmented draws")
        counts = [0] * source_count
        for record in records:
            source_index = int(record.get("source_row_index", -1))
            if source_index < 0 or source_index >= source_count:
                raise ValueError("repeated cache has an invalid source row index")
            counts[source_index] += 1
        if any(count != draws for count in counts):
            raise ValueError("repeated cache is missing augmented source draws")
        contract = {**contract, "splits": {**contract["splits"], "train": {
            **contract["splits"]["train"], "records": len(records)
        }}}
    validate_cache_manifest(train_manifest, contract, split="train")
    validate_cache_manifest(val_manifest, validation_contract, split="validation")
    mean, std = channel_statistics(train_manifest)
    mean, std = mean[:18], std[:18]
    train_dataset = FrozenOutputDataset(
        train_manifest,
        augment=OutputAugment(
            enabled=args.augment,
            # v1 zero-logit dropout created artificial 0.5 tip plateaus.
            dropout_p=0.0,
        ),
    )
    validation_dataset = FrozenOutputDataset(
        val_manifest,
        augment=OutputAugment(enabled=False),
    )
    if args.train_source_cohort == "sleepy":
        if any(not record.get("source_family") for record in train_dataset.records):
            raise ValueError("source-filtered training requires source_family on every cache row")
        train_dataset.records = [record for record in train_dataset.records
                                 if record["source_family"] == "sleepy_stars"]
        if not train_dataset.records:
            raise ValueError("source-filtered training cache has no Sleepy records")
    if args.max_train_images is not None:
        train_dataset.records = train_dataset.records[:args.max_train_images]
    if args.max_val_images is not None:
        validation_dataset.records = validation_dataset.records[:args.max_val_images]
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_frozen_outputs,
        pin_memory=device.type == "cuda",
        generator=loader_generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_frozen_outputs,
        pin_memory=device.type == "cuda",
    )
    trace_params = NoodleTraceParams(
        dense_patch_size=args.dense_patch_size,
        context_mode=args.context_mode,
        context_dilation=args.context_dilation,
        min_step_px=args.min_step_px,
        max_step_px=args.max_step_px,
    )
    start_epoch = 1
    best_smoothed_f1 = -math.inf
    recent_f1: list[float] = []
    restored_state = None
    lr_decay_extension = None
    path_relocation = None
    schedule_override = None
    if args.resume is not None:
        model, trace_params, metadata, restored_state = load_noodle_tracer_checkpoint(
            str(args.resume.expanduser().resolve()),
            device=device,
        )
        expected_signature = metadata.get("training_signature")
        if isinstance(expected_signature, dict):
            # Old baseline checkpoints predate these persisted controls.
            expected_signature = {**MODEL_CONTROL_DEFAULTS, "train_source_cohort": "all",
                                  **expected_signature}
        current_signature = training_signature(args)
        lr_decay_extension = metadata.get("lr_decay_extension")
        path_relocation = metadata.get("path_relocation")
        if args.relocate_resume_paths and isinstance(expected_signature, dict):
            moved = {
                key: {"previous": expected_signature.get(key), "current": current_signature.get(key)}
                for key in RELOCATABLE_SIGNATURE_PATHS
                if expected_signature.get(key) != current_signature.get(key)
            }
            if moved:
                if args.normalization_json is None:
                    raise ValueError("relocated resume requires an explicit --normalization-json")
                normalization = json.loads(
                    args.normalization_json.expanduser().resolve().read_text(encoding="utf-8")
                )
                if (
                    not torch.equal(model.dense_mean.flatten().cpu(),
                                    torch.as_tensor(normalization["mean"], dtype=model.dense_mean.dtype))
                    or not torch.equal(model.dense_std.flatten().cpu(),
                                       torch.as_tensor(normalization["std"], dtype=model.dense_std.dtype))
                ):
                    raise ValueError("relocated normalization values differ from the resumed checkpoint")
                expected_signature = {**expected_signature,
                                      **{key: current_signature.get(key) for key in moved}}
                path_relocation = [*(path_relocation or []),
                                   {"after_epoch": int(metadata["epoch"]), "paths": moved}]
        schedule_override = metadata.get("schedule_override")
        if (
            args.override_schedule_on_resume
            and isinstance(expected_signature, dict)
            and expected_signature != current_signature
        ):
            changed = {
                key: {"previous": expected_signature.get(key), "current": current_signature.get(key)}
                for key in SCHEDULE_SIGNATURE_KEYS
                if expected_signature.get(key) != current_signature.get(key)
            }
            others_old = {k: v for k, v in expected_signature.items() if k not in SCHEDULE_SIGNATURE_KEYS}
            others_new = {k: v for k, v in current_signature.items() if k not in SCHEDULE_SIGNATURE_KEYS}
            if changed and others_old == others_new:
                expected_signature = current_signature
                schedule_override = [*(schedule_override or []),
                                     {"after_epoch": int(metadata["epoch"]), "changed": changed}]
        if expected_signature != current_signature:
            old_horizon = expected_signature.get("lr_decay_epochs") if isinstance(expected_signature, dict) else None
            old_without_horizon = dict(expected_signature) if isinstance(expected_signature, dict) else {}
            new_without_horizon = dict(current_signature)
            old_without_horizon.pop("lr_decay_epochs", None)
            new_without_horizon.pop("lr_decay_epochs", None)
            safe_extension = (
                args.extend_lr_decay_on_resume
                and old_without_horizon == new_without_horizon
                and isinstance(old_horizon, int)
                and old_horizon < args.lr_decay_epochs
                and int(metadata["epoch"]) <= args.warmup_epochs
            )
            if not safe_extension:
                raise ValueError("resume training signature differs from current arguments")
            lr_decay_extension = {
                "previous_horizon": old_horizon,
                "new_horizon": args.lr_decay_epochs,
                "after_epoch": int(metadata["epoch"]),
                "reason": "The completed epoch was within warmup; its learning rate is unchanged.",
            }
        start_epoch = int(metadata["epoch"]) + 1
        best_smoothed_f1 = float(metadata.get("best_smoothed_f1", -math.inf))
        recent_f1 = list(metadata.get("recent_group_macro_f1", []))
    elif args.init_checkpoint is not None:
        model, trace_params, _, _ = load_noodle_tracer_checkpoint(
            str(args.init_checkpoint.expanduser().resolve()),
            device=device,
        )
        requested_geometry = (
            args.dense_patch_size,
            args.context_mode,
            args.context_dilation,
        )
        loaded_geometry = (
            model.dense_patch_size,
            model.context_mode,
            model.context_dilation,
        )
        if requested_geometry != loaded_geometry:
            raise ValueError(
                "init checkpoint geometry differs from --dense-patch-size/"
                "--context-mode/--context-dilation"
            )
        model.rgb_encoder.frozen = bool(args.freeze_rgb)
        for parameter in model.rgb_encoder.parameters():
            parameter.requires_grad_(not args.freeze_rgb)
        if not args.freeze_rgb and args.rgb_unfreeze_scope == "coarse":
            for parameter in model.rgb_encoder.fine.parameters():
                parameter.requires_grad_(False)
    else:
        model = NoodleTracer(
            dense_channels=18,
            embedding_dim=8,
            dense_patch_size=args.dense_patch_size,
            context_mode=args.context_mode,
            context_dilation=args.context_dilation,
            hidden_size=args.hidden_size,
            pretrained_rgb=args.pretrained_rgb,
            freeze_rgb=args.freeze_rgb,
            rgb_features=args.rgb_features,
            embedding_features=args.embedding_features,
            reset_recurrent_state=args.reset_recurrent_state,
            dense_mean=mean,
            dense_std=std,
            min_step_px=args.min_step_px,
            max_step_px=args.max_step_px,
        ).to(device)
    mutual.make_mutual(model)  # C_mutual: extra zero-initialised mask input channel
    if args.train_only_mask:   # C_mutual: published weights frozen; only the mask conv learns
        for p_ in model.parameters():
            p_.requires_grad_(False)
        for p_ in model.dense_stem[0].mask_conv.parameters():
            p_.requires_grad_(True)
    validate_model_options(model, args)
    if args.normalization_json is not None:
        normalization_path = args.normalization_json.expanduser().resolve()
        normalization = json.loads(normalization_path.read_text(encoding="utf-8"))
        validate_normalization_source(normalization, contract["frozen_checkpoint_sha256"])
        explicit_mean = torch.as_tensor(
            normalization["mean"], dtype=model.dense_mean.dtype, device=device
        )
        explicit_std = torch.as_tensor(
            normalization["std"], dtype=model.dense_std.dtype, device=device
        )
        if explicit_mean.numel() != 18 or explicit_std.numel() != 18:
            raise ValueError("explicit dense normalization must contain 18 mean/std values")
        if (
            not torch.isfinite(explicit_mean).all()
            or not torch.isfinite(explicit_std).all()
            or not torch.all(explicit_std > 0)
        ):
            raise ValueError("explicit dense normalization contains invalid values")
        with torch.no_grad():
            model.dense_mean.copy_(explicit_mean.reshape_as(model.dense_mean))
            model.dense_std.copy_(explicit_std.reshape_as(model.dense_std))
        if (
            not torch.equal(model.dense_mean.flatten(), explicit_mean)
            or not torch.equal(model.dense_std.flatten(), explicit_std)
        ):
            raise RuntimeError("loaded dense normalization differs from the prespecified values")
    if not args.freeze_rgb and args.rgb_unfreeze_scope == "coarse":
        model.rgb_encoder.frozen = False
        for parameter in model.rgb_encoder.fine.parameters():
            parameter.requires_grad_(False)
        for parameter in model.rgb_encoder.coarse.parameters():
            parameter.requires_grad_(True)
    rgb_parameters = [
        parameter
        for parameter in model.rgb_encoder.parameters()
        if parameter.requires_grad
    ]
    rgb_ids = {id(parameter) for parameter in rgb_parameters}
    main_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in rgb_ids
    ]
    mask_ids = {id(p) for p in model.dense_stem[0].mask_conv.parameters()}
    main_parameters = [p for p in main_parameters if id(p) not in mask_ids]
    parameter_groups = [{"params": main_parameters, "lr_multiplier": 1.0}] if main_parameters else []
    parameter_groups += [
                        {"params": list(model.dense_stem[0].mask_conv.parameters()), "lr_multiplier": args.mask_lr_mult,
                         "weight_decay": 0.0}]
    if rgb_parameters:
        parameter_groups.append(
            {
                "params": rgb_parameters,
                "lr_multiplier": args.rgb_lr_multiplier,
            }
        )
    optimizer = torch.optim.AdamW(
        parameter_groups,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    if restored_state is not None:
        optimizer.load_state_dict(restored_state["optimizer"])
        restore_rng_state(restored_state["rng"], loader_generator, scaler)
    _atomic_json(
        args.out_dir / "config.json",
        {
            **vars(args),
            "trace_params": asdict(trace_params),
            "training_signature": training_signature(args),
            "lr_decay_extension": lr_decay_extension,
            "path_relocation": path_relocation,
            "schedule_override": schedule_override,
            "loaded_dense_mean": model.dense_mean.flatten().detach().cpu().tolist(),
            "loaded_dense_std": model.dense_std.flatten().detach().cpu().tolist(),
            "normalization_json": str(args.normalization_json.resolve()) if args.normalization_json else None,
            "training_records": len(train_dataset),
            "validation_records": len(validation_dataset),
        },
    )
    metric_path = args.out_dir / "metrics.csv"
    fieldnames = [
        "epoch",
        "lr",
        "rollout_probability",
        "train_loss",
        "train_optimizer_steps",
        "train_action_loss",
        "train_state_loss",
        "train_support_loss",
        "train_endpoint_loss",
        "validation_teacher_loss",
        "validation_precision",
        "validation_recall",
        "validation_f1",
        "validation_group_macro_f1",
        "validation_chamfer_mean",
        "validation_base_completion_rate",
    ]
    with metric_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
    for epoch in range(start_epoch, args.epochs + 1):
        scale = learning_rate_scale(
            epoch,
            epochs=args.lr_decay_epochs,
            warmup_epochs=args.warmup_epochs,
            minimum_ratio=args.min_lr / args.lr,
        )
        for group in optimizer.param_groups:
            group["lr"] = args.lr * scale * float(group.get("lr_multiplier", 1.0))
        current_rollout = args.rollout_probability if args.rollout_from_start else rollout_probability(
            epoch,
            args.rollout_probability,
            args.rollout_ramp_epochs,
        )
        train_metrics = run_loader(
            model,
            train_loader,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            args=args,
            rollout_p=current_rollout,
            optimizer_steps=args.steps_per_epoch,
            progress_path=args.out_dir / "progress.json",
            epoch=epoch,
        )
        teacher_metrics = run_loader(
            model,
            validation_loader,
            device=device,
            optimizer=None,
            scaler=None,
            args=args,
            rollout_p=0.0,
        )
        rollout_metrics = free_rollout_metrics(
            model,
            validation_dataset,
            params=trace_params,
            limit=args.max_val_images,
        )
        recent_f1.append(rollout_metrics["group_macro_f1"])
        recent_f1 = recent_f1[-3:]
        smoothed = float(np.mean(recent_f1))
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "rollout_probability": current_rollout,
            "train_loss": train_metrics["loss"],
            "train_optimizer_steps": train_metrics["optimizer_steps"],
            "train_action_loss": train_metrics["action_loss"],
            "train_state_loss": train_metrics["state_loss"],
            "train_support_loss": train_metrics["support_loss"],
            "train_endpoint_loss": train_metrics["endpoint_loss"],
            "validation_teacher_loss": teacher_metrics["loss"],
            "validation_precision": rollout_metrics["precision"],
            "validation_recall": rollout_metrics["recall"],
            "validation_f1": rollout_metrics["f1"],
            "validation_group_macro_f1": rollout_metrics["group_macro_f1"],
            "validation_chamfer_mean": rollout_metrics["chamfer_mean"],
            "validation_base_completion_rate": rollout_metrics[
                "base_completion_rate"
            ],
        }
        with metric_path.open("a", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=fieldnames).writerow(row)
        metadata = {
            "epoch": epoch,
            "training_signature": training_signature(args),
            "lr_decay_extension": lr_decay_extension,
            "path_relocation": path_relocation,
            "schedule_override": schedule_override,
            "best_smoothed_f1": max(best_smoothed_f1, smoothed),
            "recent_group_macro_f1": recent_f1,
            "rollout_metrics": rollout_metrics,
        }
        training_state = {
            "optimizer": optimizer.state_dict(),
            "rng": capture_rng_state(loader_generator, scaler),
        }
        mutual.save_checkpoint(
            str(args.out_dir / "last.pt"),
            model,
            trace_params=trace_params,
            metadata=metadata,
            training_state=training_state,
        )
        if smoothed > best_smoothed_f1:
            best_smoothed_f1 = smoothed
            mutual.save_checkpoint(
                str(args.out_dir / "best.pt"),
                model,
                trace_params=trace_params,
                metadata=metadata,
                training_state=training_state,
            )
        print(json.dumps(row, sort_keys=True))
    _atomic_json(
        args.out_dir / "summary.json",
        {
            "best_smoothed_group_macro_f1": best_smoothed_f1,
            "best_checkpoint": str(args.out_dir / "best.pt"),
            "last_checkpoint": str(args.out_dir / "last.pt"),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
