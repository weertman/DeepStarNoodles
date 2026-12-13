"""Vectorised (GPU) drop-in replacement for DLC 3.0.2's PartAffinityFieldGenerator.forward.

DLC computes PAF targets in nested Python loops (batch x animals x limbs) on the CPU in the main
training process; with ~20 arms per image this starves the GPU. Same targets, computed on the
device: for each limb, every animal's field is evaluated on the output grid and, where several
animals overlap, the highest-index animal wins (as DLC's sequential overwrite does).
"""
import torch
from deeplabcut.pose_estimation_pytorch.models.target_generators.pafs_targets import PartAffinityFieldGenerator


def _fast_forward(self, stride, outputs, labels):
    dev = outputs["paf"].device
    B, _, H, W = outputs["heatmap"].shape
    coords = labels[self.label_keypoint_key].to(dev).float()          # (B, A, K, 3)
    A = coords.shape[1]
    ys = torch.arange(H, device=dev, dtype=torch.float32) * stride + stride / 2
    xs = torch.arange(W, device=dev, dtype=torch.float32) * stride + stride / 2
    y, x = torch.meshgrid(ys, xs, indexing="ij")                       # (H, W)
    x = x[None, None]; y = y[None, None]
    out = torch.zeros((B, 2 * self.num_limbs, H, W), device=dev)
    order = torch.arange(1, A + 1, device=dev, dtype=torch.float32)[None, :, None, None]
    for l, (b1, b2) in enumerate(self.graph):
        j1 = coords[:, :, b1]; j2 = coords[:, :, b2]
        vis = (j1[..., 2] > 0) & (j2[..., 2] > 0)
        vx = j2[..., 0] - j1[..., 0]; vy = j2[..., 1] - j1[..., 1]
        dist = torch.sqrt(vx ** 2 + vy ** 2)
        ok = vis & (dist > 0)
        d = torch.where(dist > 0, dist, torch.ones_like(dist))
        nx = (vx / d)[..., None, None]; ny = (vy / d)[..., None, None]  # (B, A, 1, 1)
        x1 = j1[..., 0, None, None]; y1 = j1[..., 1, None, None]
        x2 = j2[..., 0, None, None]; y2 = j2[..., 1, None, None]
        v0 = nx * x1 + ny * y1; v1 = nx * x2 + ny * y2
        lo = torch.minimum(v0, v1); hi = torch.maximum(v0, v1)
        ortho = y1 * nx - x1 * ny
        along = nx * x + ny * y                                         # (B, A, H, W)
        across = ((y * nx - x * ny) - ortho).abs() / self.width
        mask = (along >= lo) & (along <= hi) & (across <= 1) & ok[..., None, None]
        win = torch.argmax(mask.float() * order, dim=1, keepdim=True)   # last animal wins
        anym = mask.any(dim=1)
        temp = (1 - torch.gather(across, 1, win)[:, 0])
        gx = torch.gather(nx.expand(-1, -1, H, W), 1, win)[:, 0]
        gy = torch.gather(ny.expand(-1, -1, H, W), 1, win)[:, 0]
        out[:, 2 * l] = torch.where(anym, gx * temp, 0.0)
        out[:, 2 * l + 1] = torch.where(anym, gy * temp, 0.0)
    return {"paf": {"target": out}}


_orig_forward = PartAffinityFieldGenerator.forward
PartAffinityFieldGenerator.forward = _fast_forward


# ---- HeatmapPlateauGenerator (KEYPOINT mode, gradient_masking False) on the device ----
from deeplabcut.pose_estimation_pytorch.models.target_generators.heatmap_targets import (  # noqa: E402
    HeatmapGenerator, HeatmapPlateauGenerator)

_orig_hm_forward = HeatmapPlateauGenerator.forward


def _fast_hm_forward(self, stride, outputs, labels):
    if self.heatmap_mode != HeatmapGenerator.Mode.KEYPOINT or self.gradient_masking:
        return _orig_hm_forward(self, stride, outputs, labels)
    dev = outputs["heatmap"].device
    B, _, H, W = outputs["heatmap"].shape
    c = labels[self.label_keypoint_key].to(dev).float()               # (B, A, K, 3)
    if c.dim() == 3:
        c = c[:, None]
    c = c.permute(0, 2, 1, 3)                                         # (B, K, A, 3)
    A = c.shape[2]
    ys = torch.arange(H, device=dev, dtype=torch.float32) * stride + stride / 2
    xs = torch.arange(W, device=dev, dtype=torch.float32) * stride + stride / 2
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    kx = c[..., 0, None, None]; ky = c[..., 1, None, None]            # (B, K, A, 1, 1)
    vis = c[..., 2]
    dx = kx - gx; dy = ky - gy                                         # (B, K, A, H, W)
    mask = ((dx ** 2 + dy ** 2) <= self.dist_thresh_sq) & (vis > 0)[..., None, None]
    anym = mask.any(dim=2)                                             # (B, K, H, W)
    heat = anym.float()
    weights = torch.ones((B, self.num_heatmaps, H, W), device=dev)
    undefined = (vis == -1).any(dim=2)                                 # (B, K)
    weights[undefined] = 0.0
    target = {"heatmap": {"target": heat, "weights": weights}}
    if self.generate_locref:
        order = torch.arange(1, A + 1, device=dev, dtype=torch.float32)[None, None, :, None, None]
        win = torch.argmax(mask.float() * order, dim=2, keepdim=True)  # last individual wins
        lx = torch.gather(dx, 2, win)[:, :, 0] * self.locref_scale
        ly = torch.gather(dy, 2, win)[:, :, 0] * self.locref_scale
        lx = torch.where(anym, lx, 0.0); ly = torch.where(anym, ly, 0.0)
        loc = torch.stack([lx, ly], dim=2).reshape(B, 2 * self.num_heatmaps, H, W)
        m = anym.repeat_interleave(2, dim=1).long()
        target["locref"] = {"target": loc, "weights": m}
    return target


HeatmapPlateauGenerator.forward = _fast_hm_forward


# ---- optional bf16 autocast for the training forward pass (env DLC_BF16=1) ----
import os  # noqa: E402

if os.environ.get("DLC_BF16") == "1":
    from deeplabcut.pose_estimation_pytorch.runners.train import PoseTrainingRunner  # noqa: E402
    _orig_step = PoseTrainingRunner.step

    def _bf16_step(self, batch, mode="train"):
        if mode != "train" or "cond_keypoints" in batch["context"]:
            return _orig_step(self, batch, mode)
        self.optimizer.zero_grad()
        inputs = batch["image"].to(self.device).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = self.model(inputs)
        outputs = {h: {k: v.float() for k, v in o.items()} for h, o in outputs.items()}
        m = self.model.module if self._data_parallel else self.model
        target = m.get_target(outputs, batch["annotations"])
        losses = m.get_loss(outputs, target)
        losses["total_loss"].backward()
        self.optimizer.step()
        return {k: v.detach().cpu().numpy() for k, v in losses.items()}

    PoseTrainingRunner.step = _bf16_step


# ---- DEKRGenerator: same sequential semantics, innermost pixel loops vectorised with numpy ----
import numpy as _np  # noqa: E402
from deeplabcut.pose_estimation_pytorch.models.target_generators.dekr_targets import DEKRGenerator  # noqa: E402

_orig_dekr_forward = DEKRGenerator.forward


def _fast_dekr_forward(self, stride, outputs, labels):
    """DLC 3.0.2 DEKRGenerator.forward loops over every pixel in Python (~0.6 s per batch of 8 with ~10
    arms). Here the person / keypoint loops stay in the original order (the overwrite rules depend on it)
    and each keypoint's heatmap box and offset region are written with array operations."""
    stride_y, stride_x = stride, stride
    batch_size, _, output_h, output_w = outputs["heatmap"].shape
    coords = labels[self.label_keypoint_key].cpu().numpy()
    area = labels["area"].cpu().numpy()
    assert self.num_joints + 1 == coords.shape[2]
    scale = max(1 / stride_x, 1 / stride_y)
    sgm, ct_sgm = (self.pos_dist_thresh / 2) * scale, self.pos_dist_thresh * scale
    radius = self.pos_dist_thresh * scale
    hshape = batch_size, self.num_heatmaps, output_h, output_w
    heatmaps = _np.zeros(hshape, dtype=_np.float32)
    heatmap_weights = 2 * _np.ones(hshape, dtype=_np.float32)
    oshape = batch_size, self.num_joints * 2, output_h, output_w
    offset_map = _np.zeros(oshape, dtype=_np.float32)
    weight_map = _np.zeros(oshape, dtype=_np.float32)
    area_map = _np.zeros((batch_size, output_h, output_w), dtype=_np.float32)
    for b in range(batch_size):
        for person_id, p in enumerate(coords[b]):
            if not (p[:, -1] > 0).any() and not (p[:, -1] == -1).any():
                continue
            idx_center = len(p) - 1
            ct_x = int(p[-1, 0]); ct_y = int(p[-1, 1])
            ct_x_sm = (ct_x - stride_x / 2) / stride_x
            ct_y_sm = (ct_y - stride_y / 2) / stride_y
            start_x = max(int(ct_x_sm - radius), 0); start_y = max(int(ct_y_sm - radius), 0)
            end_x = min(int(ct_x_sm + radius), output_w); end_y = min(int(ct_y_sm + radius), output_h)
            a_p = area[b, person_id]
            for idx, pt in enumerate(p):
                if pt[-1] == -1:
                    heatmap_weights[b, idx] = 0.0
                    continue
                elif pt[-1] <= 0:
                    continue
                sigma = ct_sgm if idx == idx_center else sgm
                x, y = pt[0], pt[1]
                x_sm, y_sm = (x - stride_x / 2) / stride_x, (y - stride_y / 2) / stride_y
                if x_sm < 0 or y_sm < 0 or x_sm >= output_w or y_sm >= output_h:
                    continue
                ul = (int(_np.floor(x_sm - 3 * sigma - 1)), int(_np.floor(y_sm - 3 * sigma - 1)))
                br = (int(_np.ceil(x_sm + 3 * sigma + 2)), int(_np.ceil(y_sm + 3 * sigma + 2)))
                cc, dd = max(0, ul[0]), min(br[0], output_w)
                aa, bb = max(0, ul[1]), min(br[1], output_h)
                sy = _np.arange(aa, bb, dtype=_np.float64)[:, None]; sx = _np.arange(cc, dd, dtype=_np.float64)[None, :]
                joint_rg = _np.exp(-((sx - float(x_sm)) ** 2 + (sy - float(y_sm)) ** 2) / (2 * sigma ** 2))
                heatmaps[b, idx, aa:bb, cc:dd] = _np.maximum(heatmaps[b, idx, aa:bb, cc:dd], joint_rg)
                heatmap_weights[b, idx, aa:bb, cc:dd] = 1.0
                if idx != idx_center and end_x > start_x and end_y > start_y:
                    ox = offset_map[b, idx * 2, start_y:end_y, start_x:end_x]
                    oy = offset_map[b, idx * 2 + 1, start_y:end_y, start_x:end_x]
                    am = area_map[b, start_y:end_y, start_x:end_x]
                    skip = ((ox != 0) | (oy != 0)) & (am < a_p)
                    w = ~skip
                    px = _np.arange(start_x, end_x)[None, :] - x_sm
                    py = _np.arange(start_y, end_y)[:, None] - y_sm
                    ox[w] = _np.broadcast_to(px, ox.shape)[w]
                    oy[w] = _np.broadcast_to(py, oy.shape)[w]
                    wv = 1.0 / _np.sqrt(a_p)
                    weight_map[b, idx * 2, start_y:end_y, start_x:end_x][w] = wv
                    weight_map[b, idx * 2 + 1, start_y:end_y, start_x:end_x][w] = wv
                    am[w] = a_p
    heatmap_weights[heatmap_weights == 2] = self.bg_weight
    dev_h, dev_o = outputs["heatmap"].device, outputs["offset"].device
    return {"heatmap": {"target": torch.tensor(heatmaps, device=dev_h), "weights": torch.tensor(heatmap_weights, device=dev_h)},
            "offset": {"target": torch.tensor(offset_map, device=dev_o), "weights": torch.tensor(weight_map, device=dev_o)}}


DEKRGenerator.forward = _fast_dekr_forward


# ---- optional: DEKR arm centre at the arc midpoint instead of the mean of the keypoints ----
if os.environ.get("DLC_CENTER") == "mid":
    from deeplabcut.pose_estimation_pytorch.data.dataset import PoseDataset  # noqa: E402
    _orig_add_center = PoseDataset.add_center_keypoints

    def _mid_centers(keypoints):
        """Keypoints sit at equal arc length base->tip, so the arc midpoint lies between the two middle
        keypoints (K even) or on the middle one (K odd). The mean of all keypoints lies off a curved arm
        (> 8 px for 12% of training arms). Falls back to DLC's mean when a middle keypoint is not visible."""
        out = _orig_add_center(keypoints)
        K = keypoints.shape[1]
        mids = [K // 2 - 1, K // 2] if K % 2 == 0 else [K // 2]
        vis = (keypoints[:, mids, 2] > 0).all(axis=1)
        if vis.any():
            out[vis, -1, :2] = keypoints[vis][:, mids, :2].mean(axis=1)
        return out

    PoseDataset.add_center_keypoints = staticmethod(_mid_centers)
