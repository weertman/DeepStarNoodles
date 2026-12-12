"""Copy of core_snapshot noodle_tracer.trace_arms_noodle_batch (unchanged logic) that additionally records,
per arm: raw_path (unsmoothed tip->base walker positions reversed to base->tip), base_prob per step, and the
displacement the policy proposed at the terminating step (final_disp).  Used only for bases-lens analysis."""
import sys
sys.path.insert(0, "$CAMPAIGN/core_snapshot")
from deepstarnoodles.noodle_tracer import *
from deepstarnoodles.noodle_tracer import _seed_embedding, _sample_live_patches, _smooth_resample, find_peaks, _suppress_duplicates_and_fragments, EmbedDecodeParams
import numpy as np, torch
BASE_MIN_PROB = None
def trace_arms_noodle_batch(
    raw: np.ndarray | torch.Tensor,
    images: np.ndarray | torch.Tensor,
    model: NoodleTracer,
    params: NoodleTraceParams | None = None,
) -> list[list[dict]]:
    """Trace a batch of images with one GPU-resident recurrent rollout.

    Tip/base peak extraction intentionally stays on CPU to preserve the locked
    decoder contract.  All walkers from all images are flattened into one
    policy batch; path history and termination bookkeeping remain on the model
    device until the rollout finishes.
    """
    params = params or NoodleTraceParams(
        dense_patch_size=model.dense_patch_size,
        rgb_feature_patch_size=model.rgb_feature_patch_size,
        context_mode=model.context_mode,
        context_dilation=model.context_dilation,
        min_step_px=model.min_step_px,
        max_step_px=model.max_step_px,
    )
    if (
        params.dense_patch_size != model.dense_patch_size
        or params.rgb_feature_patch_size != model.rgb_feature_patch_size
        or params.context_mode != model.context_mode
        or params.context_dilation != model.context_dilation
    ):
        raise ValueError("trace patch geometry must match the model")
    device = next(model.parameters()).device
    raw_t = torch.as_tensor(raw, dtype=torch.float32, device=device)
    image_t = torch.as_tensor(images, device=device)
    if raw_t.ndim == 3:
        raw_t = raw_t[None]
    if image_t.ndim == 3:
        image_t = image_t[None]
    if image_t.ndim == 4 and image_t.shape[-1] == 3 and image_t.shape[1] != 3:
        image_t = image_t.permute(0, 3, 1, 2)
    if image_t.ndim != 4 or image_t.shape[1] != 3:
        raise ValueError("images must be aligned RGB as (B,3,H,W) or (B,H,W,3)")
    if raw_t.ndim != 4 or raw_t.shape[1] < model.dense_channels:
        raise ValueError("raw must be (B,C,H,W) with enough dense channels")
    if raw_t.shape[0] != image_t.shape[0]:
        raise ValueError("raw and images must have the same batch size")
    if raw_t.shape[-2:] != image_t.shape[-2:]:
        raise ValueError("raw and images must be spatially aligned")
    raw_t = raw_t[:, :model.dense_channels]
    batch_size = int(raw_t.shape[0])
    outputs: list[list[dict]] = [[] for _ in range(batch_size)]

    # Preserve exact SciPy peak extraction while moving only fields used by
    # host-side seed/base postprocessing: raw support, activated support/base/
    # tip, and the identity embedding.  The full 18-channel tensor stays on GPU.
    host_fields = torch.cat(
        (
            raw_t[:, 0:1],
            torch.sigmoid(raw_t[:, 0:1]),
            torch.sigmoid(raw_t[:, 8:10]),
            raw_t[:, 10 : 10 + params.embedding_dim],
        ),
        dim=1,
    ).detach().cpu().numpy()
    tips_by_image: list[np.ndarray] = []
    peak_support_by_image: list[np.ndarray | None] = []
    seed_arrays: list[np.ndarray] = []
    source_indices: list[np.ndarray] = []
    for image_index in range(batch_size):
        fields = host_fields[image_index]
        raw_support = fields[0]
        activated_support = fields[1]
        activated_tip = fields[3]
        embedding = fields[4:]
        peak_support = (
            raw_support > 0 if params.support_gated_peaks else None
        )
        tip_heat = (
            np.where(peak_support, activated_tip, 0.0)
            if peak_support is not None
            else activated_tip
        )
        tips = select_trace_seeds(
            find_peaks(tip_heat, params.tip_threshold, params.tip_nms_radius),
            max_tips=params.max_tips,
            min_separation=params.tip_seed_separation,
        )
        tips_by_image.append(tips)
        peak_support_by_image.append(peak_support)
        if not len(tips):
            continue
        seed_support = (
            peak_support
            if peak_support is not None
            else activated_support > 0.2
        )
        seed_arrays.append(
            np.stack(
                [
                    _seed_embedding(embedding, tip[:2], params, seed_support)
                    for tip in tips
                ]
            )
        )
        source_indices.append(
            np.full(len(tips), image_index, dtype=np.int64)
        )
    count = sum(len(tips) for tips in tips_by_image)
    if count == 0:
        return outputs

    tips = np.concatenate(
        [tips for tips in tips_by_image if len(tips)],
        axis=0,
    )
    positions = torch.as_tensor(tips[:, :2], dtype=torch.float32, device=device)
    image_indices = torch.as_tensor(
        np.concatenate(source_indices),
        dtype=torch.long,
        device=device,
    )
    seeds = torch.as_tensor(
        np.concatenate(seed_arrays, axis=0),
        dtype=torch.float32,
        device=device,
    )
    hidden = model.initial_state(count, device=device)
    previous = torch.zeros((count, 2), device=device)
    active = torch.ones(count, dtype=torch.bool, device=device)
    accepted = torch.zeros(count, dtype=torch.bool, device=device)
    path_history = torch.zeros(
        (count, params.max_steps + 1, 2),
        dtype=torch.float32,
        device=device,
    )
    path_history[:, 0] = positions
    path_counts = torch.ones(count, dtype=torch.long, device=device)
    path_lengths = torch.zeros(count, dtype=torch.float32, device=device)
    state_confidence = torch.zeros(count, dtype=torch.float32, device=device)
    probs_hist = torch.zeros((count, params.max_steps, 4), dtype=torch.float32, device=device)
    final_disp = torch.zeros((count, 2), dtype=torch.float32, device=device)

    stop_invalid = int(TraceState.INVALID_SEED)
    stop_base = int(TraceState.TERMINATE_BASE)
    stop_lost = int(TraceState.TERMINATE_LOST)
    stop_bounds = len(TraceState)
    stop_max_length = stop_bounds + 1
    stop_loop = stop_bounds + 2
    stop_max_steps = stop_bounds + 3
    stop_codes = torch.full(
        (count,),
        stop_max_steps,
        dtype=torch.int8,
        device=device,
    )
    pyramid = model.encode_rgb(image_t)
    height, width = raw_t.shape[-2:]
    for step_index in range(params.max_steps):
        live = torch.nonzero(active, as_tuple=False).flatten()
        if live.numel() == 0:
            break
        dense_patches, rgb_fine, rgb_coarse = _sample_live_patches(
            model,
            raw_t,
            pyramid,
            positions[live],
            image_indices[live],
        )
        displacement, state_logits, next_hidden = model.forward_step(
            dense_patches,
            rgb_fine,
            rgb_coarse,
            previous[live],
            seeds[live],
            hidden[live],
            identity_scale=params.identity_scale,
        )
        probabilities = torch.softmax(state_logits, dim=1)
        decisions = probabilities.argmax(dim=1)
        if params.lost_state_threshold is not None:
            decisions = torch.where(
                probabilities[:, int(TraceState.TERMINATE_LOST)]
                >= params.lost_state_threshold,
                decisions.new_full((), int(TraceState.TERMINATE_LOST)),
                decisions,
            )
        if params.base_state_threshold is not None:
            decisions = torch.where(
                probabilities[:, int(TraceState.TERMINATE_BASE)]
                >= params.base_state_threshold,
                decisions.new_full((), int(TraceState.TERMINATE_BASE)),
                decisions,
            )
        if BASE_MIN_PROB is not None:  # bases-lens experiment: only terminate at base when P(base) >= BASE_MIN_PROB
            weak_base = (decisions == int(TraceState.TERMINATE_BASE)) & (
                probabilities[:, int(TraceState.TERMINATE_BASE)] < BASE_MIN_PROB)
            decisions = torch.where(weak_base, decisions.new_full((), int(TraceState.CONTINUE)), decisions)
        if step_index == 0 and params.invalid_seed_threshold is not None:
            reject = (
                probabilities[:, int(TraceState.INVALID_SEED)]
                >= params.invalid_seed_threshold
            )
            alternatives = probabilities.clone()
            alternatives[:, int(TraceState.INVALID_SEED)] = -1
            non_invalid_decision = alternatives.argmax(dim=1)
            decisions = torch.where(
                reject,
                decisions.new_full((), int(TraceState.INVALID_SEED)),
                torch.where(
                    decisions == int(TraceState.INVALID_SEED),
                    non_invalid_decision,
                    decisions,
                ),
            )
        hidden[live] = next_hidden
        probs_hist[live, step_index] = probabilities[:, :4].float()
        final_disp[live] = displacement.float()
        state_confidence[live] = probabilities.gather(
            1, decisions[:, None]
        ).squeeze(1)

        terminal_local = decisions != int(TraceState.CONTINUE)
        terminal_global = live[terminal_local]
        if terminal_global.numel():
            terminal_decisions = decisions[terminal_local].to(torch.int8)
            terminal_decisions = torch.where(
                (terminal_decisions == stop_invalid) & accepted[terminal_global],
                terminal_decisions.new_full((), stop_lost),
                terminal_decisions,
            )
            stop_codes[terminal_global] = terminal_decisions
            active[terminal_global] = False

        continue_local = torch.nonzero(~terminal_local, as_tuple=False).flatten()
        if continue_local.numel() == 0:
            continue
        continue_global = live[continue_local]
        accepted[continue_global] = True
        candidates = (
            positions[continue_global] + displacement[continue_local]
        )
        in_bounds = (
            (candidates[:, 0] >= 0)
            & (candidates[:, 0] <= width - 1)
            & (candidates[:, 1] >= 0)
            & (candidates[:, 1] <= height - 1)
        )
        out_global = continue_global[~in_bounds]
        if out_global.numel():
            active[out_global] = False
            stop_codes[out_global] = stop_bounds

        valid_global = continue_global[in_bounds]
        if valid_global.numel() == 0:
            continue
        valid_candidates = candidates[in_bounds]
        valid_displacements = displacement[continue_local][in_bounds]
        positions[valid_global] = valid_candidates
        previous[valid_global] = valid_displacements
        write_slots = path_counts[valid_global]
        path_history[valid_global, write_slots] = valid_candidates
        path_counts[valid_global] = write_slots + 1
        path_lengths[valid_global] += torch.linalg.vector_norm(
            valid_displacements,
            dim=1,
        )

        max_length = path_lengths[valid_global] >= params.max_path_px
        max_length_global = valid_global[max_length]
        if max_length_global.numel():
            active[max_length_global] = False
            stop_codes[max_length_global] = stop_max_length

        loop_global = valid_global[~max_length]
        # Every still-live walker has appended exactly once per previous
        # recurrent step, so the eligible history span is shared.  Slice only
        # that populated prefix instead of comparing against all max_steps
        # preallocated slots.
        history_stop = step_index + 2 - params.loop_history
        if loop_global.numel() and history_stop > 0:
            distances = torch.linalg.vector_norm(
                path_history[loop_global, :history_stop]
                - positions[loop_global, None],
                dim=2,
            )
            looped = distances.amin(dim=1) <= params.loop_radius
            looped_global = loop_global[looped]
            if looped_global.numel():
                active[looped_global] = False
                stop_codes[looped_global] = stop_loop

    path_history_np = path_history.detach().cpu().numpy()
    probs_hist_np = probs_hist.cpu().numpy()
    final_disp_np = final_disp.cpu().numpy()
    path_counts_np = path_counts.detach().cpu().numpy()
    accepted_np = accepted.detach().cpu().numpy()
    state_confidence_np = state_confidence.detach().cpu().numpy()
    stop_codes_np = stop_codes.detach().cpu().numpy()
    seeds_np = seeds.detach().cpu().numpy()
    image_indices_np = image_indices.detach().cpu().numpy()
    stop_names = {
        stop_invalid: "invalid_seed",
        stop_base: "base",
        stop_lost: "lost",
        stop_bounds: "bounds",
        stop_max_length: "max_length",
        stop_loop: "loop",
        stop_max_steps: "max_steps",
    }
    base_peaks_by_image: list[np.ndarray] = []
    for image_index in range(batch_size):
        fields = host_fields[image_index]
        peak_support = peak_support_by_image[image_index]
        base_heat = (
            np.where(peak_support, fields[2], 0.0)
            if peak_support is not None
            else fields[2]
        )
        base_peaks_by_image.append(
            find_peaks(base_heat, params.base_threshold, 3)
        )

    for index in range(count):
        path_count = int(path_counts_np[index])
        if not accepted_np[index] or path_count < 2:
            continue
        stop_reason = stop_names[int(stop_codes_np[index])]
        if stop_reason == "lost" and not params.emit_lost:
            continue
        tip_to_base = path_history_np[index, :path_count].copy()
        length = float(np.linalg.norm(np.diff(tip_to_base, axis=0), axis=1).sum())
        if length < params.min_path_px:
            continue
        base_to_tip = tip_to_base[::-1].copy()
        image_index = int(image_indices_np[index])
        base_peaks = base_peaks_by_image[image_index]
        base_score = 0.0
        if len(base_peaks):
            distances = np.linalg.norm(base_peaks[:, :2] - base_to_tip[0], axis=1)
            nearest = int(np.argmin(distances))
            if float(distances[nearest]) <= params.base_hit_radius:
                base_score = float(base_peaks[nearest, 2])
        arm = {
            "polyline": _smooth_resample(
                base_to_tip,
                params.smooth_window,
                params.resample_spacing,
            ),
            "tip_score": float(tips[index, 2]),
            "base_score": base_score,
            "mean_step_cost": float(1.0 - state_confidence_np[index]),
            "mean_identity_dist": 0.0,
            "length_px": length,
            "island_frac": 1.0,
            "identity": (seeds_np[index].copy() if model.embedding_features
                         else np.zeros_like(seeds_np[index])),
            "state_confidence": float(state_confidence_np[index]),
            "stop_reason": stop_reason,
            "steps": path_count - 1,
            "raw_path": base_to_tip.copy(),
            "base_prob": probs_hist_np[index, :path_count, int(TraceState.TERMINATE_BASE)].copy(),
            "final_disp": final_disp_np[index].copy(),
        }
        outputs[image_index].append(arm)
    if params.suppress_duplicates and params.embedding_dim and model.embedding_features:
        outputs = [
            _suppress_duplicates_and_fragments(image_arms, EmbedDecodeParams())
            for image_arms in outputs
        ]
    return outputs

