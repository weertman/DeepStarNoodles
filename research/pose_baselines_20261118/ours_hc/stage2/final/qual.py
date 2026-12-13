"""QualHead ensemble (stage2/B_heads) for the stage-2 predictor: arm-quality logits from local end patches.

Arm score used by the chain = 0.5 * (stage-1 HistGB score + mean over the 8/4-px outputs of sigmoid(mean of the
heads' logits)) (B_heads evalh variant 'a_avg'; ends from EndFix). Same arithmetic as B_heads collect.py
(sample_patches, f16 patches), train_heads.predict (bf16 autocast) and predict_heads.py + the Hens4 logit mean.
"""
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
import heads as H
from s1fit import feats, endfix, fitting

NG = 24
OFF = np.arange(-(NG - 1), NG, 2.0)
GSs, GNn = [g.ravel() for g in np.meshgrid(OFF, OFF, indexing="ij")]
COLS = [i for i, n in enumerate(feats.FAST_NAMES) if n not in fitting.GRU_COLS]


def sample_patches(raw, x, arms_list, end):
    """(B,18,H,W) raw, (B,3,H,W) x -> per crop (A,21,24,24) f16 local-frame samples (bilinear, border)."""
    Bn = len(arms_list); Hh, W = raw.shape[-2:]
    pts = []
    for arms in arms_list:
        polys = [np.asarray(a["polyline"], np.float64)[::(1 if end == "base" else -1)] for a in arms]
        fr = [endfix._frame(d) for d in polys]
        pts.append(np.stack([d[0] + GSs[:, None] * t + GNn[:, None] * n for d, (t, n, _) in zip(polys, fr)]).reshape(-1, 2)
                   if arms else np.zeros((0, 2)))
    nmax = max([len(p) for p in pts] + [1])
    g = np.zeros((Bn, nmax, 1, 2), np.float32)
    for b, p in enumerate(pts):
        g[b, :len(p), 0, 0] = 2 * p[:, 0] / (W - 1) - 1; g[b, :len(p), 0, 1] = 2 * p[:, 1] / (Hh - 1) - 1
    src = torch.cat([raw[:, :18], x], 1)
    S = F.grid_sample(src, torch.as_tensor(g, device=raw.device), mode="bilinear", padding_mode="border",
                      align_corners=True)[..., 0]
    out = []
    for b, arms in enumerate(arms_list):
        A = len(arms)
        out.append(S[b, :, :A * len(GSs)].reshape(21, A, NG, NG).permute(1, 0, 2, 3).half() if A else None)
    return out


class QualEnsemble:
    def __init__(self, paths, device):
        self.qs, self.device = [], device
        for p in paths:
            ck = torch.load(p, map_location="cpu", weights_only=False); ar = ck["args"]
            nq = ck["q"]["mlp.6.weight"].shape[0]
            q = H.QualHead(len(COLS), use_hidden=not ar["no_hidden"], use_patch=not ar["no_patch"], n_out=nq)
            q.load_state_dict(ck["q"]); self.qs.append(q.to(device).eval())

    @torch.no_grad()
    def __call__(self, raw, x, arms_list, X_list):
        """Per crop: (n,) head probability = mean(sigmoid(mean-logit_8), sigmoid(mean-logit_4))."""
        idx = [i for i, a in enumerate(arms_list) if a]
        out = [np.zeros(0) for _ in arms_list]
        if not idx: return out
        pb = torch.cat([p for p in sample_patches(raw, x, arms_list, "base") if p is not None])
        pt = torch.cat([p for p in sample_patches(raw, x, arms_list, "tip") if p is not None])
        Xq = np.nan_to_num(np.concatenate([X_list[i][:, COLS] for i in idx]), nan=0, posinf=99, neginf=-99).astype(np.float32)
        pst = np.stack([np.r_[a["p_first"], a["p_last"], a["pb_max"], a["pl_max"], a["pc_min"]] for i in idx for a in arms_list[i]]).astype(np.float32)
        Xq, pst = torch.as_tensor(Xq, device=self.device), torch.as_tensor(pst, device=self.device)
        hid = torch.zeros((len(Xq), 3, 128), device=self.device)          # unused (heads trained with --no-hidden)
        L = []
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            for q in self.qs:
                L.append(torch.cat([q(Xq[s], pst[s], hid[s], pb[s], pt[s]).float()[:, :2]
                                    for s in [slice(i, i + 2048) for i in range(0, len(Xq), 2048)]]))
        z = torch.stack(L).mean(0).cpu().numpy()
        p = (1 / (1 + np.exp(-z))).mean(1)
        o = 0
        for i in idx:
            n = len(arms_list[i]); out[i] = p[o:o + n]; o += n
        return out
