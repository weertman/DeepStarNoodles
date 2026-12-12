#!/usr/bin/env python3
"""Head-only and Hydra-only timing at batch 16 on GPU0 (val crops), fp32 head / fp16 Hydra, CUDA-synchronised.

    python bench_head.py --ckpt final_head.pt --tau 0.3 --nms 7 --out bench_head.json
head = from Hydra's stride-4 features to the final polylines on the host (peaks, refiner, score, threshold, NMS).
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fused0 import B
from predictor import Predictor

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--tau", type=float, default=0.3)
ap.add_argument("--nms", type=float, default=0.0); ap.add_argument("--out"); ap.add_argument("--reps", type=int, default=3)
a = ap.parse_args()
rows = [json.loads(l) for l in open(B / "data/val.jsonl")]
imgs = [np.asarray(Image.open(B / "data" / r["image"]).convert("RGB")) for r in rows[:160]]
pr = Predictor("cuda", ckpt=a.ckpt, tau=a.tau, nms=a.nms)
batches = [imgs[i:i + 16] for i in range(0, 160, 16)]
xs = [torch.from_numpy(np.stack(b)).cuda().permute(0, 3, 1, 2).float() / 255 for b in batches]
feats = [pr.hydra.feats(x)[:2] for x in xs]


def head_only(f, act):
    import fused0
    fmap = torch.cat([f.float(), act], 1); hl = pr.head.heat(fmap)
    anc, hv = fused0.topk_peaks(hl, pr.K); m = torch.ones(anc.shape[:2], dtype=torch.bool, device=pr.dev)
    st, sc = pr.head.curves(fmap, pr.head.ctx(fmap), anc, hv, m)
    sc = torch.sigmoid(sc); keep = sc >= pr.tau
    pts = torch.einsum("pm,nkmc->nkpc", pr.Bout, st[-1])
    if pr.nms > 0:
        p32 = torch.einsum("pm,nkmc->nkpc", pr.B32, st[-1]); N, K = sc.shape
        D = torch.cdist(p32.reshape(N, K * 32, 2), p32.reshape(N, K * 32, 2)).reshape(N, K, 32, K, 32)
        mm = D.min(4).values.mean(2); C = (0.5 * (mm + mm.transpose(1, 2))).cpu().numpy()
        k_ = keep.cpu().numpy(); order = torch.argsort(sc.masked_fill(~keep, -1), 1, descending=True).cpu().numpy()
        for n in range(N):
            kept = []
            for i in order[n]:
                if k_[n, i]:
                    if any(C[n, i, j] <= pr.nms for j in kept): k_[n, i] = False
                    else: kept.append(i)
        keep = torch.from_numpy(k_).cuda()
    return pts.cpu().numpy(), keep.cpu().numpy()


res = {"gpu": torch.cuda.get_device_name(0), "batch": 16, "crops": 160, "tau": a.tau, "nms": a.nms, "runs": []}
with torch.no_grad():
    for _ in range(2):
        for f, act in feats: head_only(f, act)
    for rep in range(a.reps):
        torch.cuda.synchronize(); t = time.perf_counter()
        for f, act in feats: head_only(f, act)
        torch.cuda.synchronize(); th = (time.perf_counter() - t) / 160 * 1000
        torch.cuda.synchronize(); t = time.perf_counter()
        for x in xs: pr.hydra.feats(x)
        torch.cuda.synchronize(); ty = (time.perf_counter() - t) / 160 * 1000
        torch.cuda.synchronize(); t = time.perf_counter()
        for b in batches: pr.predict(b)
        torch.cuda.synchronize(); te = (time.perf_counter() - t) / 160 * 1000
        res["runs"].append(dict(head_ms_per_crop=round(th, 3), hydra_feats_ms_per_crop=round(ty, 3), end_to_end_ms_per_crop=round(te, 3)))
res["head_params"] = sum(p.numel() for p in pr.head.parameters())
print(json.dumps(res, indent=1))
if a.out:
    Path(a.out).write_text(json.dumps(res, indent=1))
