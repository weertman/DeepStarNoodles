"""SLEAP (sleap-nn) arm predictor for the common harness interface.

Each arm is one instance of a K-node chain skeleton (n0 = base ... n{K-1} = tip). The sleap-nn Predictor
(bottom-up: confmaps + PAF grouping; or top-down: anchor + centered instance) returns instances; each becomes
one polyline through its visible nodes in skeleton order, optionally smoothed/densified, then near-duplicate
instances are suppressed.

config keys:
  model_paths: list of trained model dirs (1 for bottom-up, 2 for top-down)
  batch_size, peak_threshold (float or [centroid, keypoint] for top-down), max_instances,
  min_line_scores, n_points, max_edge_length_ratio, dist_penalty_weight, min_instance_peaks,
  integral_refinement ("integral" | "none"),
  min_nodes (drop instances with fewer visible nodes), min_score (instance score threshold),
  ci_crop (override the top-down crop side at inference), tta_ci / tta_centroid (dihedral TTA, 1/2/4/8),
  ci_ensemble (list of extra CI model dirs, confmaps averaged),
  anchor_search ({"radii": [8], "dirs": 6}: also run the CI from anchors moved by each radius in each direction),
  as_select ("best": keep the candidate with the highest CI score per anchor | "all": keep all, dedup decides),
  score_mode ("centroid": centroid peak value (sleap-nn default) | "ci": mean CI peak over K nodes, missing = 0 |
  "prod": centroid * ci) used for min_score and dedup order, min_length_px, smooth ("none" | "chaikin" | "catmull"), dedup_px (symmetric mean NN distance below which the
  lower-scoring instance is removed; 0 = off),
  union (a full config dict of a second top-down pipeline, e.g. anchored on node n5), union_mode ("pool": pool
  both pipelines' arms before dedup, second pipeline's scores + union_bias | "fill": keep ours, add the second
  pipeline's arms that are farther than union_sep px (symmetric Chamfer) from every kept arm | "merge": as fill, but
  first each of our arms is paired with the second pipeline's closest arm within merge_T px and the paired nodes are
  averaged with weights peak ** merge_g, the second pipeline's times merge_wb),
  views (list of {"ci": "self"|"union", "node": k}: extra CI passes on crops centred at each predicted arm's node k)
  with as_select "avg" (average the candidates within avg_T px of the original, weights avg_w[view] * peak ** avg_g)
"""
import numpy as np
import torch


def _chaikin(p, n_iter=2):
    for _ in range(n_iter):
        if len(p) < 3:
            return p
        q = 0.75 * p[:-1] + 0.25 * p[1:]
        r = 0.25 * p[:-1] + 0.75 * p[1:]
        mid = np.empty((2 * len(q), 2)); mid[0::2] = q; mid[1::2] = r
        p = np.vstack([p[:1], mid, p[-1:]])
    return p


def _catmull(p, per_seg=8):
    if len(p) < 3:
        return p
    ext = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    t = np.linspace(0, 1, per_seg, endpoint=False)[:, None]
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(p[-1:])
    return np.vstack(out)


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
    """Test-time augmentation for a fully convolutional confmap model: average the outputs over n dihedral
    transforms of the (square) input (2: identity + h-flip; 4: + 180 deg rotations; 8: all).
    sleap-nn reads output pixel k as input coordinate stride*k; after a transform that reverses an axis the
    back-transformed pixel k holds input coordinate stride*k + stride - 1, so that axis is re-sampled onto the
    stride*k grid by linear interpolation (offsets measured with a coordinate ramp, not assumed)."""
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
    """Run a model over the batch in chunks (anchor search multiplies the number of CI crops)."""
    def __init__(self, m, n):
        super().__init__(); self.m, self.n = m, n

    def forward(self, x):
        if x.shape[0] <= self.n:
            return self.m(x)
        return torch.cat([self.m(x[i:i + self.n]) for i in range(0, x.shape[0], self.n)], 0)


class _Ens(torch.nn.Module):
    """Average the confidence maps of several centered-instance models (same crop, output stride and nodes)."""
    def __init__(self, ms):
        super().__init__(); self.ms = torch.nn.ModuleList(ms)

    def forward(self, x):
        return sum(m(x) for m in self.ms) / len(self.ms)


class Predictor:
    def __init__(self, device, model_paths, batch_size=16, peak_threshold=0.2, max_instances=None,
                 min_line_scores=0.25, n_points=10, max_edge_length_ratio=0.25, dist_penalty_weight=1.0,
                 min_instance_peaks=0, integral_refinement="integral", min_nodes=2, min_score=None,
                 min_length_px=0.0, smooth="none", dedup_px=0.0, merge_frag=False, merge_tol=0.6,
                 merge_angle=60.0, tta_centroid=1, tta_ci=1, centroid_scale=None,
                 recenter=0, recenter_anchor="mid", ci_crop=None, cen_scales=None, ci_ensemble=None,
                 anchor_search=None, as_select="best", score_mode="centroid", ci_chunk=48, cen_union=None,
                 union=None, union_bias=0.0, union_mode="pool", union_sep=8.0, views=None, avg_T=8.0, avg_g=1.0,
                 avg_w=None, merge_T=8.0, merge_g=2.0, merge_wb=0.5, **_):
        from sleap_nn.inference.predictor import Predictor as SP
        from loguru import logger
        logger.disable("sleap_nn")
        self.sp = SP.from_model_paths(
            list(model_paths), device=device, batch_size=batch_size, peak_threshold=peak_threshold,
            max_instances=max_instances, min_line_scores=min_line_scores, n_points=n_points,
            max_edge_length_ratio=max_edge_length_ratio, dist_penalty_weight=dist_penalty_weight,
            min_instance_peaks=min_instance_peaks, integral_refinement=integral_refinement)
        L = self.sp.layer  # sleap-nn 0.3.5: TopDownLayer(centroid_layer, centered_instance_layer)
        if centroid_scale is not None:  # run the centroid model at another input scale than it was trained at
            import attrs
            cl = L.centroid_layer
            cl.preprocess_config = attrs.evolve(cl.preprocess_config, scale=float(centroid_scale))
        if ci_crop is not None:  # run the centered-instance model on larger/smaller crops than it was trained on
            L.crop_size = (int(ci_crop), int(ci_crop))
        if ci_ensemble:  # extra centered-instance models whose confmaps are averaged with the main one
            ms = [L.centered_instance_layer.backend.model]
            for d in ci_ensemble:
                sp2 = SP.from_model_paths([model_paths[0], d], device=device, batch_size=batch_size, peak_threshold=peak_threshold)
                ms.append(sp2.layer.centered_instance_layer.backend.model)
            L.centered_instance_layer.backend.model = _Ens(ms)
        if tta_centroid > 1:
            L.centroid_layer.backend.model = _TTA(L.centroid_layer.backend.model, int(tta_centroid))
        if tta_ci > 1:
            L.centered_instance_layer.backend.model = _TTA(L.centered_instance_layer.backend.model, int(tta_ci))
        if cen_union:  # extra centroid models: the union of all their peaks seeds the centered-instance model
            self._install_cen_union(L, [SP.from_model_paths([d, model_paths[1]], device=device, batch_size=batch_size,
                                                            peak_threshold=peak_threshold).layer.centroid_layer for d in cen_union])
        if ci_chunk:
            L.centered_instance_layer.backend.model = _Chunk(L.centered_instance_layer.backend.model, int(ci_chunk))
        if cen_scales:
            self._install_multiscale(L, [float(x) for x in cen_scales])
        if recenter:
            self._install_recenter(L, int(recenter), recenter_anchor)
        self.M = 1
        if anchor_search:
            self.M = self._install_anchor_search(L, [float(r) for r in anchor_search.get("radii", [8])],
                                                 int(anchor_search.get("dirs", 6)))
        self.as_select, self.score_mode = as_select, score_mode
        self.min_nodes, self.min_score, self.min_length = min_nodes, min_score, min_length_px
        self.smooth, self.dedup = smooth, dedup_px
        self.merge_frag, self.merge_tol, self.merge_angle = merge_frag, merge_tol, merge_angle
        # union: a second complete top-down pipeline (e.g. anchored on another node, with its own centroid and CI
        # models, thresholds and TTA); its arms (score + union_bias) are pooled with ours before dedup
        self.sub = Predictor(device, **union) if union else None
        self.union_bias, self.union_mode, self.union_sep = float(union_bias), union_mode, float(union_sep)
        if views:  # extra CI views of every instance (see _install_views); M candidates per instance, as_select avg
            sub_ci = self.sub.sp.layer.centered_instance_layer if self.sub is not None else None
            self.M = self._install_views(L, views, sub_ci); self.views_on = True
        self.avg_T, self.avg_g = float(avg_T), float(avg_g)
        self.merge_T, self.merge_g, self.merge_wb = float(merge_T), float(merge_g), float(merge_wb)
        self.avg_w = [1.0] * self.M if avg_w is None else [float(w) for w in avg_w]

    @staticmethod
    def _install_multiscale(L, scales):
        """Multi-scale centroid: run the whole top-down pass with the centroid model at each input scale and keep
        the union of instances (near-duplicates are removed afterwards by dedup, highest instance score first)."""
        import attrs
        orig = L.predict
        cl = L.centroid_layer

        def predict(image, instances=None, instance_boxes=None):
            outs = []
            for sc in scales:
                cl.preprocess_config = attrs.evolve(cl.preprocess_config, scale=sc)
                outs.append(orig(image))
            outs = [o for o in outs if o.pred_keypoints is not None]
            if not outs:
                return orig(image)
            o0 = outs[0]; dev = o0.pred_keypoints.device
            for o in outs:
                if o.instance_valid is None:
                    o.instance_valid = torch.isfinite(o.pred_keypoints).any(-1).any(-1)
            upd = {}
            for f in ("pred_keypoints", "pred_crop_keypoints", "pred_peak_values", "pred_centroids", "pred_centroid_values",
                      "instance_scores", "instance_valid", "instance_bboxes"):
                vs = [getattr(o, f) for o in outs]
                upd[f] = torch.cat([v.to(dev) for v in vs], dim=1) if all(v is not None for v in vs) else None
            upd["crops"] = None
            return attrs.evolve(o0, **upd)

        L.predict = predict

    @staticmethod
    def _install_cen_union(L, extra):
        """Union of anchors from several centroid models (each at its own trained input scale); near-duplicate
        arms that two anchors produce are removed afterwards by dedup (highest score first)."""
        import attrs
        cl = L.centroid_layer; orig = cl.predict

        def predict(*a, **k):
            outs = [orig(*a, **k)] + [e.predict(*a, **k) for e in extra]
            outs = [o for o in outs if o.pred_centroids is not None]
            if len(outs) < 2:
                return outs[0] if outs else orig(*a, **k)
            dev = outs[0].pred_centroids.device
            c = torch.cat([o.pred_centroids.to(dev) for o in outs], 1)
            v = torch.cat([o.pred_centroid_values.to(dev) for o in outs], 1)
            return attrs.evolve(outs[0], pred_centroids=c, pred_centroid_values=v)

        cl.predict = predict

    @staticmethod
    def _install_anchor_search(L, radii, n_dirs):
        """Test-time anchor search: every centroid peak is replaced by M = 1 + len(radii) * n_dirs candidate anchors
        (the peak itself plus points on rings around it); the centered-instance model runs from each, and
        _postprocess keeps per peak the candidate whose CI peaks are most confident (as_select='best').
        The CI fails when its anchor sits > 10 px beside the arm; on blurry crops the centroid peaks often do."""
        import attrs
        offs = [(0.0, 0.0)]
        for ri, r in enumerate(radii):
            for j in range(n_dirs):
                th = 2 * np.pi * (j + 0.5 * (ri % 2)) / n_dirs  # alternate rings are rotated by half a step
                offs.append((r * np.cos(th), r * np.sin(th)))
        cl = L.centroid_layer; orig = cl.predict

        def predict(*a, **k):
            out = orig(*a, **k)
            c, v = out.pred_centroids, out.pred_centroid_values
            if c is None:
                return out
            o = torch.tensor(offs, dtype=c.dtype, device=c.device)  # (M, 2)
            B, I, _ = c.shape
            c2 = (c[:, :, None, :] + o[None, None]).reshape(B, I * len(offs), 2)
            v2 = v[:, :, None].expand(B, I, len(offs)).reshape(B, I * len(offs))
            upd = dict(pred_centroids=c2, pred_centroid_values=v2)
            if getattr(out, "pred_bboxes", None) is not None:
                upd["pred_bboxes"] = None
            return attrs.evolve(out, **upd)

        cl.predict = predict
        return len(offs)

    @staticmethod
    def _install_views(L, views, sub_ci):
        """Multi-view second stage: after the normal top-down pass, re-run a centered-instance model on crops centred
        at points of each predicted arm: view {"ci": "self"|"union", "node": k} puts the crop centre at the arm's
        predicted node k (fractional k interpolates between nodes); "union" uses the second pipeline's CI (e.g. the
        n5-anchored one, with node 5). Outputs are interleaved per instance (original first), so _postprocess sees
        groups of M = 1 + len(views) candidates; as_select "avg" averages the candidates that agree with the original
        (symmetric Chamfer < avg_T), node by node, weights avg_w[view] * peak ** avg_g.
        Hypothesis: different crops give partly independent node errors, so averaging turns near-misses into hits."""
        import attrs
        orig = L.predict

        def node_xy(kp, k):
            lo = int(np.floor(k)); t = float(k - lo)
            return kp[:, :, lo] if t == 0 else (1 - t) * kp[:, :, lo] + t * kp[:, :, lo + 1]

        def predict(image, instances=None, instance_boxes=None):
            out = orig(image)
            if out.pred_keypoints is None:
                return out
            kp = out.pred_keypoints.float()
            valid0 = torch.isfinite(kp).any(-1).any(-1)
            x_raw = L.centroid_layer._to_4d_tensor(image)
            x_sized, eff = L._sizematch_like_centroid_layer(x_raw)
            outs = [out]
            for v in views:
                c2 = node_xy(kp, float(v["node"]))
                valid = ~torch.isnan(c2).any(-1) & valid0
                c2s = torch.nan_to_num(c2) * eff.view(-1, 1, 1).to(c2.device)
                c2s[~valid] = float("nan")
                own = L.centered_instance_layer
                if v.get("ci", "self") == "union":
                    L.centered_instance_layer = sub_ci
                try:
                    o2 = L._run_stage_2(x_sized, c2s, out.pred_centroid_values, valid, eff_scale=eff)
                finally:
                    L.centered_instance_layer = own
                if o2.pred_keypoints is None:  # no valid crops: all-NaN view
                    o2 = attrs.evolve(out, pred_keypoints=torch.full_like(out.pred_keypoints, float("nan")),
                                      pred_peak_values=torch.full_like(out.pred_peak_values, float("nan")))
                outs.append(o2)
            V = len(outs); dev = out.pred_keypoints.device
            il = lambda f: torch.stack([getattr(o, f).to(dev) for o in outs], 2).reshape(
                (kp.shape[0], kp.shape[1] * V) + tuple(getattr(out, f).shape[2:]))
            return attrs.evolve(out, pred_keypoints=il("pred_keypoints"), pred_peak_values=il("pred_peak_values"),
                                instance_scores=il("instance_scores"), pred_centroid_values=il("pred_centroid_values"),
                                pred_centroids=il("pred_centroids"), instance_valid=None, pred_crop_keypoints=None,
                                instance_bboxes=None, crops=None, pred_class_inds=None, pred_class_vectors=None,
                                instance_tracking_scores=None)

        L.predict = predict
        return 1 + len(views)

    @staticmethod
    def _install_recenter(L, mode, how):
        """Second centered-instance pass: re-crop each predicted arm around its own predicted middle and predict
        it again (mode 1: keep the second pass; mode 2: keep both passes, duplicates go to dedup). The first
        anchor can sit beside the arm; the CI was trained with the arm's middle node at the crop centre."""
        import attrs
        orig = L.predict

        def anchors(kp):  # kp (B, I, K, 2) image space -> (B, I, 2)
            K = kp.shape[2]
            if how == "n4":
                return kp[:, :, K // 2]
            ok = torch.isfinite(kp).all(-1)  # (B, I, K)
            out = torch.full(kp.shape[:2] + (2,), float("nan"), device=kp.device)
            kpn = kp.detach().cpu().numpy(); okn = ok.cpu().numpy()
            for b in range(kp.shape[0]):
                for i in range(kp.shape[1]):
                    p = kpn[b, i][okn[b, i]]
                    if len(p) < 2:
                        continue
                    seg = np.linalg.norm(np.diff(p, axis=0), axis=1); cs = np.r_[0, np.cumsum(seg)]
                    t = cs[-1] / 2
                    out[b, i, 0] = float(np.interp(t, cs, p[:, 0])); out[b, i, 1] = float(np.interp(t, cs, p[:, 1]))
            return out

        def predict(image, instances=None, instance_boxes=None):
            out = orig(image)
            if out.pred_keypoints is None:
                return out
            c2 = anchors(out.pred_keypoints.float())
            valid = ~torch.isnan(c2).any(-1)
            x_raw = L.centroid_layer._to_4d_tensor(image)
            x_sized, eff = L._sizematch_like_centroid_layer(x_raw)
            c2s = torch.nan_to_num(c2) * eff.view(-1, 1, 1).to(c2.device)
            c2s[~valid] = float("nan")
            vals = out.pred_centroid_values
            out2 = L._run_stage_2(x_sized, c2s, vals, valid, eff_scale=eff)
            if mode == 1:
                return out2
            cat = lambda a, b: torch.cat([a, b.to(a.device)], dim=1)
            return attrs.evolve(out, pred_keypoints=cat(out.pred_keypoints, out2.pred_keypoints),
                                instance_scores=cat(out.instance_scores, out2.instance_scores), instance_valid=None)

        L.predict = predict

    def _merge(self, kps, scores):
        """Join chain fragments left by PAF grouping: A ends at node i, B starts at node j > i, and the gap
        B[j]-A[i] matches (j - i) node spacings within merge_tol (relative) and continues A's direction."""
        insts = [(k.astype(float).copy(), float(s) if np.isfinite(s) else 0.0) for k, s in zip(kps, scores)
                 if np.isfinite(k).all(1).any()]
        def spacing(k):
            idx = np.where(np.isfinite(k).all(1))[0]
            if len(idx) < 2:
                return None
            return float(np.median(np.linalg.norm(np.diff(k[idx], axis=0), axis=1) / np.diff(idx)))
        cos_lim = np.cos(np.deg2rad(self.merge_angle))
        while True:
            best = None
            for a, (ka, sa) in enumerate(insts):
                ia = np.where(np.isfinite(ka).all(1))[0]
                for b, (kb, sb) in enumerate(insts):
                    if a == b:
                        continue
                    ib = np.where(np.isfinite(kb).all(1))[0]
                    i, j = ia[-1], ib[0]
                    if j <= i:
                        continue
                    sp = [x for x in (spacing(ka), spacing(kb)) if x is not None]
                    if not sp:
                        continue
                    exp = (j - i) * float(np.mean(sp))
                    v = kb[j] - ka[i]; d = float(np.linalg.norm(v))
                    cost = abs(d - exp) / max(exp, 1.0)
                    if cost > self.merge_tol:
                        continue
                    dirs = []
                    if len(ia) >= 2:
                        dirs.append(ka[i] - ka[ia[-2]])
                    if len(ib) >= 2:
                        dirs.append(kb[ib[1]] - kb[j])
                    if d > 1e-6 and any(np.dot(u, v) / (np.linalg.norm(u) * d + 1e-9) < cos_lim for u in dirs):
                        continue
                    if best is None or cost < best[0]:
                        best = (cost, a, b)
            if best is None:
                break
            _, a, b = best
            ka, sa = insts[a]; kb, sb = insts[b]
            m = np.isfinite(kb).all(1); k = ka.copy(); k[m] = kb[m]
            insts = [x for n, x in enumerate(insts) if n not in (a, b)] + [(k, sa + sb)]
        if not insts:
            return np.zeros((0, kps.shape[1] if kps.ndim == 3 else 0, 2)), np.zeros(0)
        return np.stack([k for k, _ in insts]), np.array([s for _, s in insts])

    def _avg_views(self, kps, peaks, groups, scores):
        """Average each instance's view candidates (first = original) that lie within avg_T of the original."""
        pk = np.nan_to_num(peaks, nan=0.0); outk, outs = [], []
        groups = np.asarray(groups); view = groups % self.M; gid = groups // self.M  # groups = raw slot index here
        for g in np.unique(gid):
            idx = np.where(gid == g)[0]; r = idx[0]; kr = kps[r]
            if view[r] != 0:  # original missing: no reference
                continue
            okr = np.isfinite(kr).all(1)
            if okr.sum() < 2:
                outk.append(kr); outs.append(scores[r]); continue
            dr = _resample(kr[okr].astype(float))
            num = np.zeros(kr.shape); den = np.zeros(kr.shape[0])
            for j in idx:
                kj = kps[j]; ok = np.isfinite(kj).all(1)
                if j != r:
                    if ok.sum() < 2 or _sym_chamfer(_resample(kj[ok].astype(float)), dr) >= self.avg_T:
                        continue
                w = self.avg_w[view[j]] * (pk[j] ** self.avg_g + 1e-6) * ok
                num += w[:, None] * np.nan_to_num(kj); den += w
            k = np.where(okr[:, None], num / np.maximum(den, 1e-12)[:, None], np.nan)
            outk.append(k); outs.append(scores[r])
        if not outk:
            return kps[:0], scores[:0]
        return np.stack(outk), np.array(outs)

    def _dedup(self, arms, full=False):
        if self.dedup > 0 and len(arms) > 1:
            arms = sorted(arms, key=lambda a: -a[0])
            keep, dense = [], []
            for a in arms:
                r = _resample(a[1])
                if all(_sym_chamfer(r, q) > self.dedup for q in dense):
                    keep.append(a); dense.append(r)
            arms = keep
        return [a[1] for a in arms] if not full else arms

    def _postprocess(self, kps, scores, peaks=None, groups=None):
        sm = getattr(self, "score_mode", "centroid")
        if peaks is not None and len(kps):
            ci = np.nan_to_num(peaks, nan=0.0).mean(1)
            cen = np.nan_to_num(scores, nan=0.0)
            sel_s = ci
            scores = cen if sm == "centroid" else ci if sm == "ci" else cen * ci
            if groups is not None and getattr(self, "views_on", False) and getattr(self, "as_select", "best") != "avg":
                keep = np.asarray(groups) % self.M == 0  # views computed but not used: originals only
                kps, scores = kps[keep], scores[keep]
            elif groups is not None and getattr(self, "as_select", "best") == "avg":
                kps, scores = self._avg_views(kps, peaks, groups, scores)
            elif groups is not None and getattr(self, "as_select", "best") == "best" and len(kps) > 1:
                keep = []
                for g in np.unique(groups):
                    idx = np.where(groups == g)[0]
                    keep.append(idx[np.argmax(sel_s[idx])])
                keep = np.array(sorted(keep))
                kps, scores = kps[keep], scores[keep]
        if self.merge_frag and len(kps) > 1:
            kps, scores = self._merge(kps, scores)
        arms = []
        pks = np.nan_to_num(peaks, nan=0.0) if peaks is not None else np.ones(kps.shape[:2])
        for k, s, pk in zip(kps, scores, pks):
            ok = np.isfinite(k).all(1)
            if ok.sum() < self.min_nodes:
                continue
            if self.min_score is not None and np.isfinite(s) and s < self.min_score:
                continue
            p = k[ok].astype(float)
            if self.smooth == "chaikin":
                p = _chaikin(p)
            elif self.smooth == "catmull":
                p = _catmull(p)
            if np.linalg.norm(np.diff(p, axis=0), axis=1).sum() < self.min_length:
                continue
            arms.append((float(s) if np.isfinite(s) else 0.0, p, k.astype(float), pk))
        return arms  # [(score, polyline, K x 2 nodes with nan, K peaks)], dedup is applied in predict

    @torch.inference_mode()
    def predict(self, images):
        res = self._predict_scored(images)
        if self.sub is None:
            return [self._dedup(a) for a in res]
        if self.union_mode == "merge":
            return self._merge_union(res, images)
        r2 = self.sub._predict_scored(images)
        if self.union_mode == "pool":  # pool both pipelines' arms, then one dedup (highest score first)
            return [self._dedup(a + [(x[0] + self.union_bias,) + tuple(x[1:]) for x in b]) for a, b in zip(res, r2)]
        out = []  # "fill": keep our arms; add the second pipeline's (deduplicated) arms only where they are farther
        for a, b in zip(res, r2):  # than union_sep (symmetric Chamfer) from every arm kept so far
            keep = self._dedup(a); dense = [_resample(np.asarray(p, float)) for p in keep]
            for p in self.sub._dedup(b):
                r = _resample(np.asarray(p, float))
                if all(_sym_chamfer(r, q) > self.union_sep for q in dense):
                    keep.append(p); dense.append(r)
            out.append(keep)
        return out

    def _merge_union(self, res, images):
        """union_mode "merge": our arms (after min_score, dedup) are paired one to one, closest first, with the
        second pipeline's arms (any score, dedup) whose symmetric Chamfer is < merge_T; paired nodes are averaged
        (weights peak ** merge_g, the second pipeline's times merge_wb). Then the second pipeline's arms above its
        own min_score that are farther than union_sep from every kept arm are added ("fill")."""
        ms_b = self.sub.min_score; self.sub.min_score = None
        try:
            r2 = self.sub._predict_scored(images)
        finally:
            self.sub.min_score = ms_b
        out = []
        for a, b in zip(res, r2):
            A = self._dedup(a, full=True); B = self.sub._dedup(b, full=True)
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

    def _predict_scored(self, images):
        arr = np.stack([np.asarray(im, np.uint8) for im in images])
        outs = self.sp.predict(arr, make_labels=False)
        res = []
        for o in outs:
            kp = o.pred_keypoints
            if kp is None:
                res += [[] for _ in range(o.batch_size if hasattr(o, "batch_size") else 1)]
                continue
            kp = kp.detach().float().cpu().numpy() if torch.is_tensor(kp) else np.asarray(kp, float)
            sc = o.instance_scores
            sc = sc.detach().float().cpu().numpy() if torch.is_tensor(sc) else (np.asarray(sc, float) if sc is not None else np.zeros(kp.shape[:2]))
            val = o.instance_valid
            val = val.detach().cpu().numpy() if torch.is_tensor(val) else (np.asarray(val, bool) if val is not None else np.isfinite(kp).any((2, 3)))
            pv = o.pred_peak_values
            pv = pv.detach().float().cpu().numpy() if torch.is_tensor(pv) else (np.asarray(pv, float) if pv is not None else None)
            M = getattr(self, "M", 1)
            for b in range(kp.shape[0]):
                m = val[b]
                grp = (np.arange(kp.shape[1]) // M)[m] if not getattr(self, "views_on", False) else np.arange(kp.shape[1])[m]
                res.append(self._postprocess(kp[b][m], sc[b][m], None if pv is None else pv[b][m], grp if M > 1 else None))
        assert len(res) == len(images), (len(res), len(images))
        return res
