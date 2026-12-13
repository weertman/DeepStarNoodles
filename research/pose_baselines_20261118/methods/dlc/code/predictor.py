"""DeepLabCut 3 (PyTorch, bottom-up + PAF assembly) arm predictor for harness/run_predictor.py.

Each assembled individual = one arm, K keypoints p0 (base) .. p{K-1} (tip). Post-processing: drop
keypoints below `pthr`, keep assemblies with >= `min_kpts` points, connect them base->tip, optional
Chaikin smoothing, and drop near-duplicate arms (symmetric mean Chamfer < `dedupe_px`, lower score loses).

config keys: proj, shuffle, snapshot (path, or "best"/"last"), pthr, min_kpts, dedupe_px, smooth,
             predictor (dict of PAF-predictor attrs, e.g. nms_radius, sigma),
             assembler (dict of Assembler attrs, e.g. min_affinity, max_overlap, min_n_links, pcutoff),
             batch_size, max_individuals
"""
import glob, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def chaikin(p, n):
    for _ in range(n):
        if len(p) < 3:
            return p
        q = 0.75 * p[:-1] + 0.25 * p[1:]
        r = 0.25 * p[:-1] + 0.75 * p[1:]
        mid = np.empty((2 * len(q), 2)); mid[0::2] = q; mid[1::2] = r
        p = np.vstack([p[:1], mid, p[-1:]])
    return p


def resample(p, step=2.0):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if d[-1] <= 0:
        return p[:1]
    t = np.arange(0, d[-1] + 1e-6, step)
    return np.c_[np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])]


def sym_chamfer(a, b):
    d = np.linalg.norm(a[:, None] - b[None], axis=2)
    return 0.5 * (d.min(1).mean() + d.min(0).mean())


def find_snapshot(proj, shuffle, which):
    tdir = glob.glob(f"{proj}/dlc-models-pytorch/iteration-0/*shuffle{shuffle}/train")[0]
    if which not in ("best", "last"):
        return tdir, which
    snaps = glob.glob(f"{tdir}/snapshot-*.pt")
    if which == "best":
        best = [s for s in snaps if "best" in s]
        if best:
            return tdir, best[0]
    snaps = [s for s in snaps if re.search(r"snapshot-(\d+)\.pt$", s)]
    return tdir, max(snaps, key=lambda s: int(re.search(r"snapshot-(\d+)\.pt$", s).group(1)))


def poses_to_arms(poses, pthr=0.3, min_kpts=3, dedupe_px=0.0, smooth=0, extend_base=False, ring_px=0.0,
                  max_ext_px=60.0, f0=0.0, extrap_base=False, arm_thr=0.0):
    """poses: (N, K, >=3) x, y, score. Returns list of (polyline, score).

    extend_base: arm bases converge on the disc centre (neighbouring p0 labels are ~7 px apart), so p0 is
    often claimed by one assembly only; arms whose p0 is missing get a base point prepended at `ring_px`
    from the crop's disc centre (median of the detected p0s) towards their first keypoint.
    """
    poses = np.asarray(poses, float)
    okall = np.isfinite(poses[..., 0]) & (poses[..., 2] >= pthr) & (poses[..., 0] >= 0)
    centre = None
    if extend_base and okall[:, 0].any():
        centre = np.median(poses[okall[:, 0], 0, :2], axis=0)
    arms = []
    for ind, ok in zip(poses, okall):
        if ok.sum() < min_kpts or ind[ok, 2].mean() < arm_thr:
            continue
        pts = ind[ok, :2].astype(float)
        if extrap_base and len(pts) >= 2:
            # bodyparts sit at arc fractions f0 + i (1 - f0) / (K - 1); extend the first detected segment
            # back to arc fraction 0 (the base)
            K = poses.shape[1]; idx = np.flatnonzero(ok)
            s = f0 + idx[:2] * (1 - f0) / (K - 1)
            v = pts[0] - pts[1]
            ext = v * (s[0] / (s[1] - s[0]))
            n = np.linalg.norm(ext)
            if n > max_ext_px:
                ext *= max_ext_px / n
            if n > 0.5:
                pts = np.vstack([pts[0] + ext, pts])
        elif centre is not None and not ok[0]:
            v = pts[0] - centre; dn = np.linalg.norm(v)
            if ring_px < dn < max_ext_px:
                pts = np.vstack([centre + v * (ring_px / dn), pts])
        if smooth:
            pts = chaikin(pts, smooth)
        arms.append((pts, float(ind[ok, 2].mean())))
    if dedupe_px > 0 and len(arms) > 1:
        arms.sort(key=lambda a: -a[1])
        keep = []
        rs = [resample(a[0]) for a in arms]
        for i, a in enumerate(arms):
            if all(sym_chamfer(rs[i], rs[j]) >= dedupe_px for j in keep):
                keep.append(i)
        arms = [arms[i] for i in keep]
    return arms


TTA_SETS = {
    "flip2": [(0, 0, 0), (0, 1, 0)],
    "flip4": [(0, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1)],
    "d4": [(t, fx, fy) for t in (0, 1) for fx in (0, 1) for fy in (0, 1)],
}


def _fwd_img(x, t, fx, fy):
    """x (..., H, W): optional transpose, then flip x (W), then flip y (H)."""
    if t:
        x = x.transpose(-1, -2)
    if fx:
        x = x.flip(-1)
    if fy:
        x = x.flip(-2)
    return x


def _inv_map(m, t, fx, fy, vec):
    """Invert _fwd_img on an output map; vec: m is (B, C, 2, H, W) with (x, y) components."""
    if fy:
        m = m.flip(-1 - 1)
    if fx:
        m = m.flip(-1)
    if vec:
        m = m.clone()
        if fy:
            m[:, :, 1] = -m[:, :, 1]
        if fx:
            m[:, :, 0] = -m[:, :, 0]
    if t:
        m = m.transpose(-1, -2)
        if vec:
            m = m.flip(2)
    return m


def make_dekr_tta_forward(model, transforms):
    """Dihedral TTA for DEKR: raw heatmaps (keypoints + centre) and offset vectors (grid units, per keypoint
    (x, y)) are mapped back to the original frame and averaged. Grid cell g <-> pixel 4g+2 is symmetric under
    flips, so a flipped offset map is exactly the negated, index-flipped map (no constant shift)."""
    orig = model.forward

    def forward(x, **kw):
        acc = None
        for t, fx, fy in transforms:
            o = orig(_fwd_img(x, t, fx, fy), **kw)["bodypart"]
            hm = _inv_map(o["heatmap"].float(), t, fx, fy, False)
            of = o["offset"].float()
            B, C, H, W = of.shape
            of = _inv_map(of.reshape(B, C // 2, 2, H, W), t, fx, fy, True).reshape(B, C, H, W)
            if acc is None:
                acc = [hm, of]
            else:
                acc[0] = acc[0] + hm; acc[1] = acc[1] + of
        n = len(transforms)
        return {"bodypart": {"heatmap": acc[0] / n, "offset": acc[1] / n}}
    return forward


def make_refine(r=2, tau=0.1, sigma=None, kpts=None, mode="mean"):
    """Replacement for DEKRPredictor._update_pose_with_heatmaps: move each regressed keypoint to the
    heatmap-weighted mean position (weights max(h - tau, 0), optional Gaussian prior around the regressed
    point) inside a (2r+1)^2-cell window of its own keypoint heatmap; unchanged if the window has no weight.
    mode "peak": move it instead to the nearest local maximum (3x3) above tau within r cells, refined to sub-cell
    precision by the heatmap-weighted mean of its 3x3 neighbourhood. kpts: keypoint indices to refine (default all)."""
    import torch
    import torch.nn.functional as F

    def update(_poses, kpt_heatmaps):
        poses = _poses.clone()                      # (B, N, K, 2) grid units
        B, N, K, _ = poses.shape
        h, w = kpt_heatmaps.shape[2:]
        if mode == "peak":
            hmf = kpt_heatmaps.float()
            pk = (F.max_pool2d(hmf, 3, 1, 1) == hmf) & (hmf > tau)
            ii = torch.arange(K, device=poses.device) if kpts is None else torch.tensor(kpts, device=poses.device)
            for b in range(B):
                for k in ii.tolist():
                    ys, xs = torch.nonzero(pk[b, k], as_tuple=True)
                    if len(xs) == 0:
                        continue
                    # sub-cell peak positions from the 3x3 neighbourhood
                    hp = F.pad(hmf[b, k], (1, 1, 1, 1))
                    off = torch.tensor([-1, 0, 1], device=poses.device)
                    wy = hp[(ys[:, None, None] + 1 + off[None, :, None]), (xs[:, None, None] + 1 + off[None, None, :])]
                    sw = wy.sum((1, 2)).clamp(min=1e-9)
                    px = xs.float() + (wy.sum(1) * off.float()).sum(1) / sw
                    py = ys.float() + (wy.sum(2) * off.float()).sum(1) / sw
                    d = torch.hypot(poses[b, :, k, 0, None] - px[None], poses[b, :, k, 1, None] - py[None])
                    dm, j = d.min(1)
                    ok = dm < r
                    poses[b, :, k, 0] = torch.where(ok, px[j], poses[b, :, k, 0])
                    poses[b, :, k, 1] = torch.where(ok, py[j], poses[b, :, k, 1])
            return poses
        d = torch.arange(-r, r + 1, device=poses.device, dtype=poses.dtype)
        dy, dx = torch.meshgrid(d, d, indexing="ij")
        cx = torch.round(poses[..., 0]).clamp(0, w - 1)
        cy = torch.round(poses[..., 1]).clamp(0, h - 1)
        X = cx[..., None, None] + dx; Y = cy[..., None, None] + dy          # (B, N, K, S, S)
        inb = (X >= 0) & (X < w) & (Y >= 0) & (Y < h)
        Xi = X.clamp(0, w - 1).long(); Yi = Y.clamp(0, h - 1).long()
        hm = kpt_heatmaps.float().reshape(B, 1, K, h * w).expand(B, N, K, h * w)
        idx = (Yi * w + Xi).reshape(B, N, K, -1)
        v = torch.gather(hm, 3, idx).reshape(X.shape)
        wt = (v - tau).clamp(min=0) * inb
        if sigma:
            d2 = (X - poses[..., 0, None, None]) ** 2 + (Y - poses[..., 1, None, None]) ** 2
            wt = wt * torch.exp(-d2 / (2 * sigma ** 2))
        sw = wt.sum((-1, -2))
        nx = (wt * X).sum((-1, -2)) / sw.clamp(min=1e-9)
        ny = (wt * Y).sum((-1, -2)) / sw.clamp(min=1e-9)
        ok = sw > 1e-6
        if kpts is not None:
            sel = torch.zeros(K, dtype=torch.bool, device=poses.device); sel[list(kpts)] = True
            ok = ok & sel
        poses[..., 0] = torch.where(ok, nx, poses[..., 0]).to(poses.dtype)
        poses[..., 1] = torch.where(ok, ny, poses[..., 1]).to(poses.dtype)
        return poses
    return update


def make_dekr_fused_forward(pred, win=1, mode="fuse", power=1.0):
    """Replacement for DEKRPredictor.forward (pose NMS off). Each centre peak's pose is built from the
    (2 win + 1)^2 grid cells around the peak instead of the peak cell alone:
    mode "fuse": mean of the regressed poses weighted by centre heatmap ** power (a local ensemble of offsets);
    mode "select": the neighbour cell whose regressed pose has the highest mean keypoint-heatmap value;
    mode "fusehm": weights = centre heatmap ** power x mean keypoint-heatmap value of that cell's pose."""
    import torch
    import torch.nn.functional as F

    def forward(stride, outputs):
        heatmaps, offsets = outputs["heatmap"], outputs["offset"]
        if pred.apply_sigmoid:
            heatmaps = F.sigmoid(heatmaps)
        posemap = pred.offset_to_pose(offsets)
        B, Jc, h, w = heatmaps.shape
        J = Jc - 1
        ctr = heatmaps[:, -1]
        pose_ind, ctr_scores = pred.get_top_values(ctr.clone())          # (B, N)
        N = pose_ind.shape[1]
        posemap = posemap.permute(0, 2, 3, 1).reshape(B, h * w, J, 2)
        py, px = pose_ind // w, pose_ind % w
        d = torch.arange(-win, win + 1, device=heatmaps.device)
        dy, dx = torch.meshgrid(d, d, indexing="ij")
        Y = (py[..., None] + dy.reshape(-1)).clamp(0, h - 1); X = (px[..., None] + dx.reshape(-1)).clamp(0, w - 1)
        nb = Y * w + X                                                    # (B, N, S)
        S = nb.shape[-1]
        bi = torch.arange(B, device=heatmaps.device)[:, None, None]
        cand = posemap[bi, nb]                                            # (B, N, S, J, 2)
        cw = ctr.reshape(B, -1)[bi, nb].clamp(min=0) ** power             # (B, N, S)
        if mode in ("select", "fusehm"):
            hv = pred.get_heat_value(cand.reshape(B, N * S, J, 2), heatmaps).reshape(B, N, S, J).mean(-1)
        if mode == "select":
            j = hv.argmax(-1)
            poses = cand[torch.arange(B)[:, None], torch.arange(N)[None], j]
        else:
            wt = cw if mode == "fuse" else cw * hv
            poses = (cand * wt[..., None, None]).sum(2) / wt.sum(2).clamp(min=1e-9)[..., None, None]
        center_score = ctr_scores.unsqueeze(-1).expand(B, -1, J).unsqueeze(-1)
        score = center_score * pred.get_heat_value(poses, heatmaps).unsqueeze(-1)
        poses = poses.clone()
        poses[..., 0] = poses[..., 0] * stride + 0.5 * stride
        poses[..., 1] = poses[..., 1] * stride + 0.5 * stride
        return {"poses": torch.cat([poses, score], dim=3)}
    return forward


def make_tta_forward(model, transforms):
    """Test-time augmentation for the bottom-up model: run every dihedral transform of the input, map
    heatmaps (probabilities), locref offsets and PAF vectors back to the original frame, average."""
    import torch
    orig = model.forward

    def forward(x, **kw):
        acc = None
        for t, fx, fy in transforms:
            o = orig(_fwd_img(x, t, fx, fy), **kw)["bodypart"]
            hm = torch.sigmoid(o["heatmap"].float())
            B, K, H, W = hm.shape
            hm = _inv_map(hm, t, fx, fy, False)
            lr = _inv_map(o["locref"].float().reshape(B, K, 2, H, W), t, fx, fy, True)
            pf = o["paf"].float()
            pf = _inv_map(pf.reshape(B, pf.shape[1] // 2, 2, H, W), t, fx, fy, True)
            if acc is None:
                acc = [hm, lr, pf]
            else:
                acc[0] = acc[0] + hm; acc[1] = acc[1] + lr; acc[2] = acc[2] + pf
        n = len(transforms)
        hm = (acc[0] / n).clamp(1e-6, 1 - 1e-6)
        B, K, H, W = hm.shape
        return {"bodypart": {"heatmap": torch.log(hm / (1 - hm)), "locref": (acc[1] / n).reshape(B, 2 * K, H, W),
                             "paf": (acc[2] / n).reshape(B, -1, H, W)}}
    return forward


class Predictor:
    def __init__(self, device="cuda", proj=None, shuffle=1, snapshot="best", pthr=0.3, min_kpts=3,
                 dedupe_px=0.0, smooth=0, extend_base=False, ring_px=0.0, max_ext_px=60.0, f0=0.0, extrap_base=False, arm_thr=0.0, predictor=None, assembler=None, batch_size=8, max_individuals=None,
                 tta=None, scale=1.0, dekr_pool=None, dekr_fuse=None, refine=None, num_animals=None, ensemble=None, **_):
        from deeplabcut.pose_estimation_pytorch.apis.utils import get_pose_inference_runner
        from deeplabcut.pose_estimation_pytorch.config import read_config_as_dict
        tdir, snap = find_snapshot(proj, shuffle, snapshot)
        cfg = read_config_as_dict(f"{tdir}/pytorch_config.yaml")
        for k, v in (predictor or {}).items():
            cfg["model"]["heads"]["bodypart"]["predictor"][k] = v
        if refine:   # DEKR: sub-cell heatmap refinement of the regressed keypoints (see make_refine)
            cfg["model"]["heads"]["bodypart"]["predictor"]["use_heatmap"] = True
        if num_animals:   # DEKR: number of centre candidates kept per image
            cfg["model"]["heads"]["bodypart"]["predictor"]["num_animals"] = int(num_animals)
        cfg["inference"]["multithreading"]["enabled"] = False
        self.runner = get_pose_inference_runner(cfg, snapshot_path=snap, batch_size=batch_size, device=device,
                                                max_individuals=max_individuals)
        if assembler:   # PAF models only (DEKR has no assembler)
            asm = self.runner.model.heads["bodypart"].predictor.assembler
            for k, v in assembler.items():
                setattr(asm, k, v)
        if dekr_pool:   # DEKR centre NMS window (DLC hard-codes a 5x5 max-pool on the stride-4 centre heatmap)
            import torch.nn.functional as F
            k = int(dekr_pool)
            self.runner.model.heads["bodypart"].predictor.max_pool = lambda h: F.max_pool2d(h, k, 1, k // 2)
        if dekr_fuse:   # DEKR: build each pose from the cells around its centre peak (make_dekr_fused_forward)
            pr = self.runner.model.heads["bodypart"].predictor
            pr.forward = make_dekr_fused_forward(pr, **dekr_fuse)
        if ensemble:   # DEKR model ensemble: average raw heatmaps and offsets of models with identical heads
            import torch
            models = [self.runner.model]
            for e in ensemble:
                td2, sn2 = find_snapshot(proj, e["shuffle"], e["snapshot"])
                if "/" not in sn2:
                    sn2 = f"{td2}/{sn2}"
                cfg2 = read_config_as_dict(f"{td2}/pytorch_config.yaml")
                cfg2["inference"]["multithreading"]["enabled"] = False
                models.append(get_pose_inference_runner(cfg2, snapshot_path=sn2, batch_size=batch_size,
                                                        device=device).model)
            fwds = [m.forward for m in models]
            wts = [1.0] + [float(e.get("weight", 1.0)) for e in ensemble]

            def ens_forward(x, **kw):
                acc = None
                for f, wt in zip(fwds, wts):
                    o = f(x, **kw)["bodypart"]
                    o = {k: wt * v.float() for k, v in o.items()}
                    acc = o if acc is None else {k: acc[k] + o[k] for k in acc}
                return {"bodypart": {k: v / sum(wts) for k, v in acc.items()}}
            self.runner.model.forward = ens_forward
        if refine:
            self.runner.model.heads["bodypart"].predictor._update_pose_with_heatmaps = make_refine(**refine)
        self.snapshot = snap
        self.scale = float(scale)
        if tta:
            m = self.runner.model
            dekr = "DEKR" in type(m.heads["bodypart"]).__name__
            m.forward = (make_dekr_tta_forward if dekr else make_tta_forward)(m, TTA_SETS[tta])
        self.pp = dict(pthr=pthr, min_kpts=min_kpts, dedupe_px=dedupe_px, smooth=smooth, extend_base=extend_base,
                       ring_px=ring_px, max_ext_px=max_ext_px, f0=f0, extrap_base=extrap_base, arm_thr=arm_thr)

    def raw(self, images):
        if self.scale != 1.0:   # network input resolution (model trained on crops resized by the same factor)
            import cv2
            images = [cv2.resize(im, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_LINEAR)
                      for im in images]
        out = self.runner.inference([np.ascontiguousarray(im) for im in images])
        res = []
        for o in out:
            q = np.array(o["bodyparts"], dtype=float)
            if self.scale != 1.0:
                ok = q[..., 0] >= 0
                q[..., :2] = np.where(ok[..., None], q[..., :2] / self.scale, q[..., :2])
            res.append(q)
        return res

    def predict(self, images):
        return [[a for a, _ in poses_to_arms(p, **self.pp)] for p in self.raw(images)]
