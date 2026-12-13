"""DeepLabCut 3 BUCTD arm predictor: bottom-up PAF model (conditions) -> conditional top-down model (CTD,
CondPreNet + RTMPose head) that re-predicts every arm in a 256 x 256 crop around its condition.

config keys: bu (dict of predictor.Predictor kwargs: proj, shuffle, snapshot, tta, ...),
             ctd_proj, ctd_shuffle, ctd_snapshot, cond_pthr, cond_min_kpts, cond_arm_thr,
             post-processing of the CTD poses as in predictor.poses_to_arms (pthr, min_kpts, dedupe_px, smooth,
             extend_base, ring_px, arm_thr), batch_size (CTD crops per batch)
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from predictor import Predictor as BUPredictor, find_snapshot, poses_to_arms  # noqa: E402
import fast_condenc  # noqa: E402,F401  (GPU condition encoding, same values as DLC's)


def conditions(bu_poses, pthr=0.02, min_kpts=2, arm_thr=0.0, dedupe_px=0.0, all_visible=True):
    """BU poses -> CTD conditions (N, K, 3). Arms are selected as the BU post-processing does (keypoints with
    score >= pthr, >= min_kpts of them, mean score >= arm_thr, Chamfer dedupe, higher score wins). With
    all_visible (default) every keypoint of a kept arm is passed (DEKR regresses all K; CTD was trained on fully
    labelled arms), scores floored at 1e-3; otherwise keypoints below pthr are marked missing (score 0)."""
    from predictor import resample, sym_chamfer
    q = np.asarray(bu_poses, float).copy()
    ok = np.isfinite(q[..., 0]) & (q[..., 2] >= pthr) & (q[..., 0] >= 0)
    cand = [i for i in range(len(q)) if ok[i].sum() >= min_kpts and q[i, ok[i], 2].mean() >= arm_thr]
    if dedupe_px > 0 and len(cand) > 1:
        cand.sort(key=lambda i: -q[i, ok[i], 2].mean())
        rs = {i: resample(q[i, ok[i], :2]) for i in cand}
        keep = []
        for i in cand:
            if all(sym_chamfer(rs[i], rs[j]) >= dedupe_px for j in keep):
                keep.append(i)
        cand = keep
    q = q[cand, :, :3]; ok = ok[cand]
    if all_visible:
        bad = ~(np.isfinite(q[..., 0]) & (q[..., 0] >= 0))
        q[..., 2] = np.maximum(q[..., 2], 1e-3)
        q[bad] = 0.0
    else:
        q[~ok] = 0.0
    return q


class Predictor:
    def __init__(self, device="cuda", bu=None, ctd_proj=None, ctd_shuffle=7, ctd_snapshot="last", cond_pthr=0.02,
                 cond_min_kpts=2, cond_arm_thr=0.0, cond_dedupe_px=0.0, cond_all_visible=True, pthr=0.0, min_kpts=2, dedupe_px=5.0, smooth=2, extend_base=False,
                 ring_px=8.0, max_ext_px=60.0, arm_thr=0.0, batch_size=64, **_):
        from deeplabcut.pose_estimation_pytorch.apis.utils import get_pose_inference_runner
        from deeplabcut.pose_estimation_pytorch.config import read_config_as_dict
        self.bu = BUPredictor(device, **bu)
        tdir, snap = find_snapshot(ctd_proj, ctd_shuffle, ctd_snapshot)
        cfg = read_config_as_dict(f"{tdir}/pytorch_config.yaml")
        cfg["inference"]["multithreading"]["enabled"] = False
        cfg["inference"]["conditions"] = None
        self.ctd = get_pose_inference_runner(cfg, snapshot_path=snap, batch_size=batch_size, device=device,
                                             max_individuals=64)
        self.snapshot = snap
        self.cond = dict(pthr=cond_pthr, min_kpts=cond_min_kpts, arm_thr=cond_arm_thr, dedupe_px=cond_dedupe_px,
                         all_visible=cond_all_visible)
        self.pp = dict(pthr=pthr, min_kpts=min_kpts, dedupe_px=dedupe_px, smooth=smooth, extend_base=extend_base,
                       ring_px=ring_px, max_ext_px=max_ext_px, arm_thr=arm_thr)

    def raw(self, images):
        bu = self.bu.raw(images)
        out = [None] * len(images)
        todo = []
        for i, (im, q) in enumerate(zip(images, bu)):
            c = conditions(q, **self.cond)
            if len(c) == 0:
                out[i] = np.zeros((0, q.shape[1], 3))
            else:
                todo.append((i, np.ascontiguousarray(im), c))
        if todo:
            res = self.ctd.inference([(im, {"cond_kpts": c}) for _, im, c in todo])
            for (i, _, c), r in zip(todo, res):
                p = np.asarray(r["bodyparts"])[..., :3]
                out[i] = p[: len(c)]
        return out

    def predict(self, images):
        return [[a for a, _ in poses_to_arms(p, **self.pp)] for p in self.raw(images)]
