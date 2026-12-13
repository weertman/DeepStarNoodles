"""Frozen SLEAP (sleap-nn 0.3.5) arm predictor for the common harness interface (harness/run_predictor.py).

Task encoding: each arm is one instance of an 8-node chain skeleton n0 (base) ... n7 (tip).

Two standard SLEAP top-down pipelines run on every crop:
  A ("n4"): centroid model (ConvNeXt-T UNet-style decoder, input scaled to 0.75) finds one anchor per arm at
            node n4; a centered-instance (CI) model (ConvNeXt-T) predicts all 8 nodes on a 256-px crop around
            each anchor.
  B ("n5"): the same with anchor node n5 (both models fine-tuned from A's).
CI test-time augmentation: the CI confidence maps are averaged over the 8 dihedral transforms of each crop.
Per arm: polyline through its visible nodes (peak >= threshold) in skeleton order; instance score =
centroid peak x mean CI node peak; arms with < min_nodes nodes or score < min_score are dropped; near-duplicates
(symmetric mean nearest-neighbour distance < dedup_px) are removed, highest score first.
Union ("merge"): A's arms are paired one to one, closest first, with B's arms (any score) within merge_T px;
paired nodes are averaged with weights peak ** merge_g (B's times merge_wb). Then B's arms above B's own
min_score that are farther than union_sep px from every kept arm are added.

This is the code path of code/predictor.py that produced best.json (td_k8_union@n4best+n5final_merge_ttaci8_tuned)
with the unused experimental options removed.

config.json keys:
  n4, n5: {"model_paths": [centroid_dir, ci_dir], "peak_threshold": [centroid, ci], "min_score", "min_nodes",
           "dedup_px", "tta_ci"}; dirs relative to /workspace/pb (= three levels above this file) or absolute
  batch_size: images per sleap-nn forward pass (predict() takes any number; sleap-nn splits them)
  ci_chunk: CI crops per forward pass (each pass runs tta_ci transforms)
  merge_T, merge_g, merge_wb, union_sep: union rule above
"""
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PB = HERE.parents[2]  # /workspace/pb on the pod (final -> sleap -> methods -> pb); relative model paths start here


def _resample(p, step=2.0):
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    if s[-1] < 1e-6:
        return p[:1]
    t = np.linspace(0, s[-1], max(2, int(np.ceil(s[-1] / step)) + 1))
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)


def _sym_chamfer(a, b):
    d = np.linalg.norm(a[:, None] - b[None], axis=-1)
    return 0.5 * (d.min(1).mean() + d.min(0).mean())


class _TTA(torch.nn.Module):
    """Average a fully convolutional confmap model's outputs over n dihedral transforms of the square input
    (2: identity + h-flip; 4: + 180 deg rotations; 8: all). sleap-nn reads output pixel k as input coordinate
    stride*k; after a transform that reverses an axis the back-transformed pixel k holds input coordinate
    stride*k + stride - 1, so that axis is re-sampled onto the stride*k grid by linear interpolation (offsets are
    measured with a coordinate ramp, not assumed)."""
    _T = [(0, False), (0, True), (2, False), (2, True), (1, False), (3, False), (1, True), (3, True)]

    def __init__(self, m, n):
        super().__init__(); self.m, self.n = m, n

    @staticmethod
    def _fwd(x, k, f):
        return torch.rot90(torch.flip(x, dims=[-1]) if f else x, k, dims=[-2, -1])

    @staticmethod
    def _inv(y, k, f):
        y = torch.rot90(y, -k, dims=[-2, -1])
        return torch.flip(y, dims=[-1]) if f else y

    def forward(self, x):
        acc = None
        for k, f in self._T[:self.n]:
            y = self._inv(self.m(self._fwd(x, k, f)), k, f)
            st = x.shape[-1] // y.shape[-1]
            if st > 1:
                h, w = x.shape[-2:]
                for ax, ramp in ((-1, torch.arange(w, device=x.device).view(1, 1, 1, w).expand(1, 1, h, w).float()),
                                 (-2, torch.arange(h, device=x.device).view(1, 1, h, 1).expand(1, 1, h, w).float())):
                    r = self._inv(self._fwd(ramp, k, f)[..., ::st, ::st], k, f)
                    ref = torch.arange(r.shape[ax], device=x.device).float() * st
                    ref = ref.view(1, 1, 1, -1) if ax == -1 else ref.view(1, 1, -1, 1)
                    off = float((r - ref).mean())  # 0 or st - 1
                    if off > 0.5:
                        a = off / st  # weight of the previous sample
                        prev = torch.cat([y.narrow(ax, 0, 1), y.narrow(ax, 0, y.shape[ax] - 1)], dim=ax)
                        y = (1 - a) * y + a * prev
            acc = y if acc is None else acc + y
        return acc / self.n


class _Chunk(torch.nn.Module):
    """Run a model over the batch of CI crops in chunks of n (bounds GPU memory for crowded batches)."""
    def __init__(self, m, n):
        super().__init__(); self.m, self.n = m, n

    def forward(self, x):
        if x.shape[0] <= self.n:
            return self.m(x)
        return torch.cat([self.m(x[i:i + self.n]) for i in range(0, x.shape[0], self.n)], 0)


class _TopDown:
    """One SLEAP top-down pipeline (centroid + centered instance) returning scored arms per image."""

    def __init__(self, device, model_paths, peak_threshold, min_score, min_nodes, dedup_px, tta_ci, batch_size,
                 ci_chunk):
        from sleap_nn.inference.predictor import Predictor as SP
        paths = [str(p if Path(p).is_absolute() else PB / p) for p in model_paths]
        # sleap-nn defaults of the original experiments, passed explicitly (bottom-up-only ones are inert here)
        self.sp = SP.from_model_paths(
            paths, device=device, batch_size=int(batch_size), peak_threshold=list(peak_threshold),
            max_instances=None, min_line_scores=0.25, n_points=10, max_edge_length_ratio=0.25,
            dist_penalty_weight=1.0, min_instance_peaks=0, integral_refinement="integral")
        L = self.sp.layer  # sleap-nn 0.3.5: TopDownLayer(centroid_layer, centered_instance_layer)
        ci = L.centered_instance_layer.backend
        if int(tta_ci) > 1:
            ci.model = _TTA(ci.model, int(tta_ci))
        if ci_chunk:
            ci.model = _Chunk(ci.model, int(ci_chunk))
        self.min_score = None if min_score is None else float(min_score)
        self.min_nodes, self.dedup = int(min_nodes), float(dedup_px)

    def scored(self, arr, min_score):
        """arr: (B, 512, 512, 3) uint8 -> per image [(score, polyline, K x 2 nodes with nan, K peaks)]."""
        res = []
        for o in self.sp.predict(arr, make_labels=False):
            kp = o.pred_keypoints
            if kp is None:
                res += [[] for _ in range(o.batch_size if hasattr(o, "batch_size") else 1)]
                continue
            np_ = lambda t: t.detach().float().cpu().numpy() if torch.is_tensor(t) else np.asarray(t, float)
            kp, pv = np_(kp), np_(o.pred_peak_values)
            sc = np_(o.instance_scores) if o.instance_scores is not None else np.zeros(kp.shape[:2])
            val = o.instance_valid
            val = val.detach().cpu().numpy() if torch.is_tensor(val) else (
                np.asarray(val, bool) if val is not None else np.isfinite(kp).any((2, 3)))
            for b in range(kp.shape[0]):
                m = val[b]
                k_b, pk = kp[b][m], np.nan_to_num(pv[b][m], nan=0.0)
                s_b = np.nan_to_num(sc[b][m], nan=0.0) * pk.mean(1)  # centroid peak x mean CI node peak
                arms = []
                for k, s, p in zip(k_b, s_b, pk):
                    ok = np.isfinite(k).all(1)
                    if ok.sum() < self.min_nodes or (min_score is not None and s < min_score):
                        continue
                    arms.append((float(s), k[ok].astype(float), k.astype(float), p))
                res.append(self._dedup(arms))
        assert len(res) == len(arr), (len(res), len(arr))
        return res

    def _dedup(self, arms):
        if self.dedup <= 0 or len(arms) < 2:
            return arms
        keep, dense = [], []
        for a in sorted(arms, key=lambda a: -a[0]):
            r = _resample(a[1])
            if all(_sym_chamfer(r, q) > self.dedup for q in dense):
                keep.append(a); dense.append(r)
        return keep


class Predictor:
    def __init__(self, device, n4, n5, batch_size=32, ci_chunk=24, merge_T=8.0, merge_g=2.0, merge_wb=0.5,
                 union_sep=8.0, **_):
        from loguru import logger
        logger.disable("sleap_nn")
        self.a = _TopDown(device, batch_size=batch_size, ci_chunk=ci_chunk, **n4)
        self.b = _TopDown(device, batch_size=batch_size, ci_chunk=ci_chunk, **n5)
        self.merge_T, self.merge_g, self.merge_wb, self.union_sep = (float(merge_T), float(merge_g),
                                                                     float(merge_wb), float(union_sep))

    @torch.inference_mode()
    def predict(self, images):
        if not len(images):
            return []
        arr = np.stack([np.asarray(im, np.uint8) for im in images])
        ra = self.a.scored(arr, self.a.min_score)
        rb = self.b.scored(arr, None)  # B's arms at any score take part in the merge; its min_score gates the fill
        ms_b = self.b.min_score
        out = []
        for A, B in zip(ra, rb):
            dA = [_resample(x[1]) for x in A]; dB = [_resample(x[1]) for x in B]
            pairs = sorted((_sym_chamfer(p, q), i, j) for i, p in enumerate(dA) for j, q in enumerate(dB))
            ua, ub, mate = set(), set(), {}
            for d, i, j in pairs:
                if d >= self.merge_T:
                    break
                if i in ua or j in ub:
                    continue
                ua.add(i); ub.add(j); mate[i] = j
            keep = []
            for i, x in enumerate(A):
                if i not in mate:
                    keep.append(x[1]); continue
                y = B[mate[i]]; ka, kb = x[2], y[2]
                both = np.isfinite(ka).all(1) & np.isfinite(kb).all(1); k = ka.copy()
                wa = x[3][both] ** self.merge_g + 1e-6; wb = self.merge_wb * y[3][both] ** self.merge_g + 1e-6
                k[both] = (wa[:, None] * ka[both] + wb[:, None] * kb[both]) / (wa + wb)[:, None]
                keep.append(k[np.isfinite(k).all(1)])
            dense = [_resample(p) for p in keep]
            for y, q in zip(B, dB):
                if ms_b is not None and y[0] < ms_b:
                    continue
                if all(_sym_chamfer(q, r) > self.union_sep for r in dense):
                    keep.append(y[1]); dense.append(q)
            out.append(keep)
        return out
