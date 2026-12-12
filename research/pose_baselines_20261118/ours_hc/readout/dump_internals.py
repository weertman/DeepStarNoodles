#!/usr/bin/env python3
"""Dump the fused network's internal outputs (E22 single checkpoint, best/config_r3_e22.json) for visualisation.

    CUDA_VISIBLE_DEVICES=1 python dump_internals.py --crops <crops.jsonl> --out <dir> [--uids uid1,uid2,...] [--check preds.json]

One compressed npz per crop (<out>/<uid>.npz) with
  image_path      str, the crop image (512x512 RGB) the dump was made from
  map_stride      float, crop px per dense-map cell (the YOLO26s trunk runs at 640, so 512/160 = 3.2)
  dense_act       (18,h,w) fp16 Hydra-contract maps, activated: 0 support, 1 centreline (sigmoid), 2 dx, 3 dy (tanh),
                  4 progress, 5 mouth, 6 madreporite, 7 anus, 8 arm base, 9 arm tip (sigmoid), 10-17 arm embedding (raw)
  dense_names     (18,) str channel names
  anchor_heat     (h,w) fp16 sigmoid of the arm mid-point anchor heat map
  prop_xy         (K,2) proposal seed points (crop px): K=48 anchor-heat peaks then 16 tip-heat peaks
  prop_type       (K,) 0 = anchor peak, 1 = tip peak
  prop_heat       (K,) sigmoid of the heat value at the seed (the proposal's own score)
  curves          (S,K,100,2) curves at each stage: S=3 -> 0 initial spline from the seed, 1 after refiner 1, 2 after refiner 2
  ctrl            (S,K,10,2) the cubic B-spline control points behind `curves`
  score           (K,) final score (sigmoid) of each final curve (read along the final curve)
  above_tau       (K,) bool score >= tau (0.25)
  keep            (K,) bool kept after tau and the built-in Chamfer NMS (5 px): the network's output
  final_curves    (n_keep,100,2) the kept curves, base -> tip (identical to the predictor's output)
  tau, nms        float
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image

BEST = Path("$CAMPAIGN/ours_hc/fused/stage1/best")
NAMES = ["support", "centreline", "dx", "dy", "progress", "mouth", "madreporite", "anus", "arm_base", "arm_tip"] + [f"emb{i}" for i in range(8)]

ap = argparse.ArgumentParser()
ap.add_argument("--crops", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--uids", default=""); ap.add_argument("--check", default="")
ap.add_argument("--batch", type=int, default=8)
a = ap.parse_args()

import importlib.util
spec = importlib.util.spec_from_file_location("fused_pred", BEST / "predictor.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
cfg = json.loads((BEST / "config_r3_e22.json").read_text()); cfg["cuda_graph"] = False
P = mod.Predictor("cuda", **cfg)
net = P.net

rows = [json.loads(l) for l in open(a.crops)]
if a.uids:
    want = a.uids.split(","); by = {r["uid"]: r for r in rows}; rows = [by[u] for u in want]
root = Path(a.crops).parent
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
check = json.load(open(a.check)) if a.check else None
maxdiff = 0.0; nmismatch = 0


@torch.no_grad()
def run(x):
    if P.cl:
        x = x.contiguous(memory_format=torch.channels_last)
    with torch.autocast("cuda", dtype=P.dtype or torch.float32, enabled=P.dtype is not None):
        p4, p8, raw18, al = net.dense(x)
        maps, ctx, act = net.arm_inputs(p4, p8, raw18, al)
        anc, hv, pt = net.proposals(al, raw18)
        m = torch.ones(anc.shape[:2], dtype=torch.bool, device=x.device)
        st, sc = net.arm(maps, ctx, anc, hv, pt, m)
    score = torch.sigmoid(sc.float())
    ctrl_final = st[-1].float()
    # threshold + NMS exactly as Predictor._core
    keep = score >= P.tau; above = keep.clone()
    N, K = score.shape
    p32 = torch.einsum("pm,nkmc->nkpc", P.B32, ctrl_final)
    D = torch.cdist(p32.reshape(N, K * 32, 2), p32.reshape(N, K * 32, 2)).reshape(N, K, 32, K, 32)
    mm = D.min(4).values.mean(2)
    close = (0.5 * (mm + mm.transpose(1, 2))) <= P.nms
    order = torch.argsort(score.masked_fill(~keep, -1), 1, descending=True)
    close = torch.gather(torch.gather(close, 1, order[:, :, None].expand(-1, -1, K)), 2, order[:, None, :].expand(-1, K, -1))
    ks = torch.gather(keep, 1, order)
    for i in range(K):
        sup = close[:, i] & ks[:, i:i + 1]; sup[:, :i + 1] = False; ks = ks & ~sup
    keep = torch.zeros_like(keep).scatter(1, order, ks)
    ctrl = torch.stack([s.float() for s in st], 1)                                   # (N,S,K,10,2)
    curves = torch.einsum("pm,nskmc->nskpc", P.Bout, ctrl)
    return act, anc, hv, pt, ctrl, curves, score, above, keep


for i in range(0, len(rows), a.batch):
    b = rows[i:i + a.batch]
    imgs = [np.asarray(Image.open(root / r["image"]).convert("RGB")) for r in b]
    x = torch.from_numpy(np.stack(imgs)).cuda().permute(0, 3, 1, 2).float().div_(255)
    act, anc, hv, pt, ctrl, curves, score, above, keep = [t.cpu() for t in run(x)]
    for j, r in enumerate(b):
        k = keep[j].numpy()
        fc = curves[j, -1][k].double().numpy()
        if check is not None:
            ref = [np.asarray(p, float) for p in check[r["uid"]]]
            if len(ref) != len(fc):
                nmismatch += 1
            else:
                for rp in ref:
                    maxdiff = max(maxdiff, float(np.abs(fc - rp[None]).max(axis=(1, 2)).min()) if len(fc) else 0.0)
        np.savez_compressed(out / f"{r['uid']}.npz",
                            image_path=str((root / r["image"]).resolve()), map_stride=np.float32(512 / act.shape[-1]),
                            dense_act=act[j, :18].numpy().astype(np.float16), dense_names=np.array(NAMES),
                            anchor_heat=act[j, 18].numpy().astype(np.float16),
                            prop_xy=anc[j].numpy().astype(np.float32), prop_type=pt[j].numpy().astype(np.int8),
                            prop_heat=torch.sigmoid(hv[j]).numpy().astype(np.float32),
                            curves=curves[j].numpy().astype(np.float32), ctrl=ctrl[j].numpy().astype(np.float32),
                            score=score[j].numpy().astype(np.float32), above_tau=above[j].numpy(), keep=k,
                            final_curves=fc.astype(np.float32), tau=np.float32(P.tau), nms=np.float32(P.nms))
print(json.dumps({"crops": len(rows), "out": str(out), "check": bool(check), "count_mismatch": nmismatch, "max_px_diff_vs_check": round(maxdiff, 4)}))
