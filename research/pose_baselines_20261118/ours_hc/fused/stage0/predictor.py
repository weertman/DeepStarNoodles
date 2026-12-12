"""Stage-0 fused head (frozen published Hydra + parallel arm head) in the harness Predictor interface.

config: ckpt (head checkpoint), tau (score threshold, chosen on val), nms (Chamfer NMS radius px, 0 = off),
        K (proposals per crop), npts (points per output polyline), models (folder with hydra.pt)
Everything after the uint8 images happens here on the GPU: /255, Hydra, anchor peaks, refiner, score threshold, NMS.
Output polylines run base -> tip.
"""
import sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


class Predictor:
    def __init__(self, device="cuda", ckpt=str(HERE / "final_head.pt"), tau=0.3, nms=0.0, K=48, npts=100,
                 models="$DSN_REPO/MODELS"):
        from fused0 import FrozenHydra, ArmHead, bspline_basis
        self.dev = torch.device(device)
        self.hydra = FrozenHydra(device, models)
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.head = ArmHead().to(self.dev).eval(); self.head.load_state_dict(sd["head"])
        self.tau, self.nms, self.K = float(tau), float(nms), int(K)
        self.Bout = torch.from_numpy(bspline_basis(npts)).to(self.dev)
        self.B32 = torch.from_numpy(bspline_basis(32)).to(self.dev)

    @torch.no_grad()
    def raw(self, x):
        from fused0 import topk_peaks
        f, act, _ = self.hydra.feats(x)
        fmap = torch.cat([f.float(), act], 1)
        hl = self.head.heat(fmap)
        anc, hv = topk_peaks(hl, self.K)
        mask = torch.ones(anc.shape[:2], dtype=torch.bool, device=self.dev)
        stages, sc = self.head.curves(fmap, self.head.ctx(fmap), anc, hv, mask)
        return stages[-1], torch.sigmoid(sc)

    @torch.no_grad()
    def predict(self, images):
        x = torch.from_numpy(np.stack(images)).to(self.dev).permute(0, 3, 1, 2).float().div_(255)
        ctrl, sc = self.raw(x)
        keep = sc >= self.tau
        pts = torch.einsum("pm,nkmc->nkpc", self.Bout, ctrl)
        if self.nms > 0:
            p32 = torch.einsum("pm,nkmc->nkpc", self.B32, ctrl)
            N, K = sc.shape
            D = torch.cdist(p32.reshape(N, K * 32, 2), p32.reshape(N, K * 32, 2)).reshape(N, K, 32, K, 32)
            m = D.min(4).values.mean(2)                                   # (N,K,K): mean over i's points of NN dist to j
            C = 0.5 * (m + m.transpose(1, 2))
            order = torch.argsort(sc.masked_fill(~keep, -1), 1, descending=True)
            C, keep = C.cpu().numpy(), keep.cpu().numpy(); order = order.cpu().numpy()
            for n in range(N):
                kept = []
                for i in order[n]:
                    if not keep[n, i]:
                        continue
                    if any(C[n, i, j] <= self.nms for j in kept):
                        keep[n, i] = False
                    else:
                        kept.append(i)
            keep = torch.from_numpy(keep).to(self.dev)
        pts = pts.cpu().numpy(); keep = keep.cpu().numpy()
        return [[pts[n, k].astype(np.float64) for k in np.nonzero(keep[n])[0]] for n in range(len(images))]
