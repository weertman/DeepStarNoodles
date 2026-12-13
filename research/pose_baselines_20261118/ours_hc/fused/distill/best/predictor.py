"""Stage-1 fused arm network (one trunk + Hydra's dense heads + arm head) in the harness Predictor interface.

config: ckpt (network checkpoint), tau (score threshold, chosen on val), nms (built-in Chamfer NMS radius px, 0 = off),
        npts (points per output polyline), amp ("bf16" | "fp16" | "off"), channels_last (bool),
        score_mode ("o2o" default | "o2m" | "geo": which score head ranks the curves, for checkpoints with the o2m head),
        cuda_graph (bool: capture the whole fixed-shape forward + NMS once per batch size and replay it; cuts kernel-launch
        overhead at small batch), graph_max_batch (graphs only for batches up to this size; larger batches run eagerly)
Everything after the uint8 images runs here: /255, network, proposals, refiner, threshold (and NMS) on the GPU; only
the kept polylines go to the host. Output polylines run base -> tip.
"""
import sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
CODE = Path("$CAMPAIGN/ours_hc/fused/distill/code")
sys.path.insert(0, str(CODE))


class Predictor:
    def __init__(self, device="cuda", ckpt=None, tau=0.3, nms=0.0, npts=100, amp="bf16", channels_last=True, ktip=-1, cuda_graph=False, graph_max_batch=4, score_mode="o2o"):
        from net import FusedNet, net_kwargs, bspline_basis
        self.dev = torch.device(device)
        sd = torch.load(ckpt, map_location="cpu", weights_only=False); ar = sd["args"]
        self.net = FusedNet(ar["trunk"], pretrained=False, **net_kwargs(ar))
        self.net.load_state_dict(sd["model"]); self.net.to(self.dev).eval()
        if ktip >= 0:
            self.net.Ktip = int(ktip)
        self.net.score_mode = score_mode
        if channels_last:
            self.net = self.net.to(memory_format=torch.channels_last)
        self.cl = bool(channels_last)
        self.tau, self.nms = float(tau), float(nms)
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp)
        self.Bout = torch.from_numpy(bspline_basis(npts)).to(self.dev)
        self.B32 = torch.from_numpy(bspline_basis(32)).to(self.dev)
        self.use_graph = bool(cuda_graph) and self.dev.type == "cuda"; self.graphs = {}; self.gmax = int(graph_max_batch)

    @torch.no_grad()
    def _core(self, x):
        """x (N,3,512,512) float 0..1 -> output polylines (N,K,npts,2) and keep mask (N,K); fixed shapes, no host sync."""
        if self.cl:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=self.dtype or torch.float32, enabled=self.dtype is not None):
            _, _, ctrl, sc = self.net.infer(x)
        keep = sc >= self.tau
        if self.nms > 0:
            N, K = sc.shape
            p32 = torch.einsum("pm,nkmc->nkpc", self.B32, ctrl)
            D = torch.cdist(p32.reshape(N, K * 32, 2), p32.reshape(N, K * 32, 2)).reshape(N, K, 32, K, 32)
            m = D.min(4).values.mean(2)
            close = (0.5 * (m + m.transpose(1, 2))) <= self.nms                 # (N,K,K)
            order = torch.argsort(sc.masked_fill(~keep, -1), 1, descending=True)
            close = torch.gather(torch.gather(close, 1, order[:, :, None].expand(-1, -1, K)), 2, order[:, None, :].expand(-1, K, -1))
            ks = torch.gather(keep, 1, order)
            for i in range(K):                                                # greedy, vectorised over the batch
                sup = close[:, i] & ks[:, i:i + 1]
                sup[:, :i + 1] = False
                ks = ks & ~sup
            keep = torch.zeros_like(keep).scatter(1, order, ks)
        return torch.einsum("pm,nkmc->nkpc", self.Bout, ctrl), keep

    @torch.no_grad()
    def predict(self, images):
        x = torch.from_numpy(np.stack(images)).to(self.dev).permute(0, 3, 1, 2).float().div_(255)
        if self.use_graph and x.shape[0] <= self.gmax:
            N = x.shape[0]
            if N not in self.graphs:
                xs = x.clone()
                st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st):
                    for _ in range(3):
                        self._core(xs)
                torch.cuda.current_stream().wait_stream(st)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    outs = self._core(xs)
                self.graphs[N] = (g, xs, outs)
            g, xs, outs = self.graphs[N]
            xs.copy_(x); g.replay()
            pts, keep = outs
        else:
            pts, keep = self._core(x)
        n_idx, k_idx = torch.nonzero(keep, as_tuple=True)
        sel = pts[n_idx, k_idx].double().cpu().numpy(); n_idx = n_idx.cpu().numpy()
        out = [[] for _ in images]
        for n, p in zip(n_idx, sel):
            out[n].append(p)
        return out
