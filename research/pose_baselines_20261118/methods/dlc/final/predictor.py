"""Frozen DeepLabCut 3 baseline for harness/run_predictor.py (exp r5_dekr_w32_t9_cmid_e040_pool3).

DeepLabCut 3.0.2, PyTorch engine, multi-animal bottom-up DEKR (net_type dekr_w32: HRNet-W32 backbone + DEKRHead).
Task encoding: every arm is one DLC "individual" with K = 8 bodyparts p0 (base) .. p7 (tip) at equal arc length.

predict(images):
  1. DLC's own inference runner (normalise, pad to /32, HRNet-W32, DEKR head) on the whole list, internally in
     batches of `batch_size`;
  2. DEKR decoding with DLC's DEKRPredictor (centre heatmap peaks -> one regressed 8-point pose per peak), with
     pose NMS off, combined keypoint scores, no heatmap snapping, and a 3x3 centre max-pool instead of DLC's
     hard-coded 5x5;
  3. post-processing per pose: keep keypoints with score >= pthr, keep poses with >= min_kpts of them and mean
     keypoint score >= arm_thr, join them base -> tip, Chaikin-smooth `smooth` times.

config keys (config.json): pytorch_config, snapshot (absolute, or relative to this file's folder), predictor
(DEKRPredictor attribute overrides), dekr_pool, pthr, min_kpts, arm_thr, smooth, batch_size.
"""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def chaikin(p, n):
    for _ in range(n):
        if len(p) < 3:
            return p
        q = 0.75 * p[:-1] + 0.25 * p[1:]
        r = 0.25 * p[:-1] + 0.75 * p[1:]
        mid = np.empty((2 * len(q), 2)); mid[0::2] = q; mid[1::2] = r
        p = np.vstack([p[:1], mid, p[-1:]])
    return p


def poses_to_arms(poses, pthr, min_kpts, arm_thr, smooth):
    """poses: (N, K, 3) x, y, score in 512-px crop coordinates (missing keypoints have x < 0)."""
    poses = np.asarray(poses, float)
    if poses.size == 0:
        return []
    okall = np.isfinite(poses[..., 0]) & (poses[..., 2] >= pthr) & (poses[..., 0] >= 0)
    arms = []
    for ind, ok in zip(poses, okall):
        if ok.sum() < min_kpts or ind[ok, 2].mean() < arm_thr:
            continue
        pts = ind[ok, :2].astype(float)
        if smooth:
            pts = chaikin(pts, smooth)
        arms.append(pts)
    return arms


def _path(p):
    p = Path(p)
    return p if p.is_absolute() else HERE / p


class Predictor:
    def __init__(self, device="cuda", pytorch_config="weights/pytorch_config.yaml", snapshot="weights/snapshot-040.pt",
                 predictor=None, dekr_pool=3, pthr=0.05, min_kpts=6, arm_thr=0.1, smooth=2, batch_size=32, **_):
        import torch.nn.functional as F
        from deeplabcut.pose_estimation_pytorch.apis.utils import get_pose_inference_runner
        from deeplabcut.pose_estimation_pytorch.config import read_config_as_dict
        cfg = read_config_as_dict(str(_path(pytorch_config)))
        for k, v in (predictor or {}).items():
            cfg["model"]["heads"]["bodypart"]["predictor"][k] = v
        cfg["inference"]["multithreading"]["enabled"] = False
        self.runner = get_pose_inference_runner(cfg, snapshot_path=str(_path(snapshot)), batch_size=int(batch_size),
                                                device=device)
        if dekr_pool:   # centre-peak NMS window (DLC hard-codes a 5x5 max-pool on the stride-4 centre heatmap)
            k = int(dekr_pool)
            self.runner.model.heads["bodypart"].predictor.max_pool = lambda h: F.max_pool2d(h, k, 1, k // 2)
        self.pp = dict(pthr=float(pthr), min_kpts=int(min_kpts), arm_thr=float(arm_thr), smooth=int(smooth))

    def predict(self, images):
        out = self.runner.inference([np.ascontiguousarray(im) for im in images])
        return [poses_to_arms(np.array(o["bodyparts"], dtype=float), **self.pp) for o in out]
