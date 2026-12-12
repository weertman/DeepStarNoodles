# SNAPSHOT (2026-11-26) of ours_hc/temporal/diagnose/diag_predictor.py (diagnosis agent), frozen for the harness cache.
"""Diagnostic wrapper around the fused-family harness Predictor (H9, D4): same forward, plus every internal.

    from diag_predictor import DiagPredictor, H9_DIR, D4_DIR
    P = DiagPredictor(H9_DIR, device="cuda")            # reads <dir>/config.json; cuda_graph forced off (eager)
    polys, internals = P.predict_full(list_of_uint8_512x512_rgb)

polys: exactly what the original Predictor.predict returns (kept curves, ascending proposal index, base -> tip, 100 pts).
internals (one dict per image, numpy):
  anc      (K,2)  proposal seed px (K = 48 anchor-heatmap peaks then Ktip = 16 tip-heatmap peaks)
  hv       (K,)   seed heat logit;  ptype (K,) 0 = anchor-peak proposal, 1 = tip-peak proposal
  ctrl     (K,10,2) final B-spline control points (crop px)  -> polyline = basis(n) @ ctrl
  init_ctrl(K,10,2) control points before refinement
  score    (K,)   keep probability (sigmoid of the o2o score head)
  keep_tau (K,)   score >= tau;  keep (K,) final keep after built-in NMS (== the polylines returned)
  nms_m    (K,K)  one-sided mean NN distance (32-pt curves) from curve i to curve j (GPU, fp32, as the built-in NMS);
                  the built-in NMS uses sym = 0.5 (m + m.T) <= nms radius
  supp_by  (K,)   index of the kept proposal that suppressed it (-1 if not suppressed by NMS)
  rank     (K,)   NMS processing rank (score order, threshold-failed curves last)
  anchor_logit (128,128) fp16, tip_logit (128,128) fp16, support (128,128) fp16 (sigmoid), centreline (128,128) fp16 (sigmoid)
The module never edits the model folders: it imports their predictor/net code read-only.
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, torch

H9_DIR = Path("$CAMPAIGN/ours_hc/fused/ssl/best")
D4_DIR = Path("$CAMPAIGN/ours_hc/fused/distill/best")


def load_base(best_dir):
    spec = importlib.util.spec_from_file_location(f"pred_{Path(best_dir).parent.name}", Path(best_dir) / "predictor.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.Predictor


def basis(n):
    """Cubic B-spline basis (n,10) of the network (net.bspline_basis); polyline = basis(n) @ ctrl."""
    sys.path.insert(0, str(H9_DIR.parent / "code"))
    from net import bspline_basis
    return bspline_basis(n)


def nms_keep(score, m, tau, radius, mode="sym"):
    """CPU replica of the built-in greedy NMS. score (K,), m (K,K) one-sided distances.
    mode 'sym' = 0.5 (m + m.T) (built in); 'min' = min(m, m.T) (containment: a partial copy lying on a longer
    curve is suppressed); 'max' = max(m, m.T). Returns keep (K,) bool and supp_by (K,) int."""
    keep0 = score >= tau
    if mode == "sym":
        d = 0.5 * (m + m.T)
    elif mode == "min":
        d = np.minimum(m, m.T)
    else:
        d = np.maximum(m, m.T)
    K = len(score)
    keep = keep0.copy(); supp = np.full(K, -1)
    if radius <= 0:
        return keep, supp
    order = np.argsort(-np.where(keep0, score, -1.0), kind="stable")
    for a, i in enumerate(order):
        if not keep[i]:
            continue
        for j in order[a + 1:]:
            if keep[j] and d[i, j] <= radius:
                keep[j] = False; supp[j] = i
    return keep, supp


class DiagPredictor:
    def __init__(self, best_dir, device="cuda", **over):
        cfg = json.loads((Path(best_dir) / "config.json").read_text())
        cfg.update(over); cfg["cuda_graph"] = False
        self.cfg = cfg
        self.base = load_base(best_dir)(device, **cfg)

    @torch.no_grad()
    def predict(self, images):
        """The original Predictor.predict (eager)."""
        return self.base.predict(images)

    @torch.no_grad()
    def predict_full(self, images):
        b = self.base; net = b.net
        x = torch.from_numpy(np.stack(images)).to(b.dev).permute(0, 3, 1, 2).float().div_(255)
        if b.cl:
            x = x.contiguous(memory_format=torch.channels_last)
        # == FusedNet.infer, step by step, same autocast
        with torch.autocast("cuda", dtype=b.dtype or torch.float32, enabled=b.dtype is not None):
            p4, p8, raw18, al = net.dense(x)
            maps, ctx, _ = net.arm_inputs(p4, p8, raw18, al)
            anc, hv, pt = net.proposals(al, raw18)
            msk = torch.ones(anc.shape[:2], dtype=torch.bool, device=x.device)
            st, sc = net.arm(maps, ctx, anc, hv, pt, msk)
            p = torch.sigmoid(sc.float())
            if net.score_mode != "o2o" and net.arm.s2 is not None:
                p2 = torch.sigmoid(net.arm.s2.float())
                p = p2 if net.score_mode == "o2m" else torch.sqrt(p * p2)
        ctrl = st[-1].float(); sc = p
        # == Predictor._core threshold + NMS (fp32, outside autocast), keeping the intermediates
        keep = sc >= b.tau; keep_tau = keep.clone()
        N, K = sc.shape
        p32 = torch.einsum("pm,nkmc->nkpc", b.B32, ctrl)
        D = torch.cdist(p32.reshape(N, K * 32, 2), p32.reshape(N, K * 32, 2)).reshape(N, K, 32, K, 32)
        m = D.min(4).values.mean(2)                                           # (N,K,K) one-sided i -> j
        supp_by = torch.full((N, K), -1, dtype=torch.long, device=x.device)
        order = torch.argsort(sc.masked_fill(~keep, -1), 1, descending=True)
        if b.nms > 0:
            close = (0.5 * (m + m.transpose(1, 2))) <= b.nms
            close = torch.gather(torch.gather(close, 1, order[:, :, None].expand(-1, -1, K)), 2, order[:, None, :].expand(-1, K, -1))
            ks = torch.gather(keep, 1, order)
            sb = torch.full((N, K), -1, dtype=torch.long, device=x.device)     # in rank space
            for i in range(K):
                sup = close[:, i] & ks[:, i:i + 1]
                sup[:, :i + 1] = False
                sb = torch.where(sup & (sb < 0), torch.full_like(sb, i), sb)
                ks = ks & ~sup
            keep = torch.zeros_like(keep).scatter(1, order, ks)
            # rank -> proposal index
            sbk = torch.where(sb >= 0, torch.gather(order, 1, sb.clamp(min=0)), sb)
            supp_by = torch.zeros_like(supp_by).scatter(1, order, sbk)
        pts = torch.einsum("pm,nkmc->nkpc", b.Bout, ctrl)
        n_idx, k_idx = torch.nonzero(keep, as_tuple=True)
        sel = pts[n_idx, k_idx].double().cpu().numpy(); n_idx = n_idx.cpu().numpy()
        polys = [[] for _ in images]
        for n, q in zip(n_idx, sel):
            polys[n].append(q)
        rank = torch.argsort(order, 1)
        f16 = lambda t: t.float().cpu().numpy().astype(np.float16)
        C = lambda t: t.cpu().numpy()
        internals = []
        for n in range(N):
            internals.append(dict(anc=C(anc[n]).astype(np.float32), hv=C(hv[n]).astype(np.float32), ptype=C(pt[n]).astype(np.int8),
                                  ctrl=C(ctrl[n]), init_ctrl=C(st[0][n].float()), score=C(sc[n]), keep_tau=C(keep_tau[n]),
                                  keep=C(keep[n]), nms_m=C(m[n]), supp_by=C(supp_by[n]).astype(np.int16), rank=C(rank[n]).astype(np.int16),
                                  anchor_logit=f16(al[n]), tip_logit=f16(raw18[n, 9]), support=f16(torch.sigmoid(raw18[n, 0].float())),
                                  centreline=f16(torch.sigmoid(raw18[n, 1].float()))))
        return polys, internals
