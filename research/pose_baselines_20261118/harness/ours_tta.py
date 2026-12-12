#!/usr/bin/env python3
"""Our pipeline with test-time augmentation over the 8 dihedral views of the crop.

Stage 1 (views):  python ours_tta.py views --labels data/val.jsonl --out ours_tta/val_views.json [--device cpu]
   runs the published Hydra + tracer once per view and maps each view's arms back to the crop.
Stage 2 (fuse):   fuse(per_view_arms, views, merge_px, vote) -> arms
   arms from all chosen views are linked when their Chamfer distance is below merge_px (connected
   components); a cluster is kept if it has arms from at least `vote` distinct views; the kept arm is
   the cluster's medoid (smallest summed Chamfer to the other members).
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

S = 511.0
def fwd_img(img, v):          # v = (transpose, hflip, vflip)
    t, h, vf = v
    if t: img = img.transpose(1, 0, 2)
    if h: img = img[:, ::-1]
    if vf: img = img[::-1]
    return np.ascontiguousarray(img)
def inv_pts(p, v):
    t, h, vf = v; p = np.asarray(p, float).copy()
    if vf: p[:, 1] = S - p[:, 1]
    if h: p[:, 0] = S - p[:, 0]
    if t: p = p[:, ::-1].copy()
    return p
VIEWS = [(0, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1), (1, 0, 0), (1, 1, 0), (1, 0, 1), (1, 1, 1)]

def chamfer(a, b):
    d = np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1))
    return 0.5 * (d.min(1).mean() + d.min(0).mean())

def resample(p, spacing=4.0):
    p = np.asarray(p, float); seg = np.linalg.norm(np.diff(p, axis=0), axis=1); s = np.r_[0, np.cumsum(seg)]
    if s[-1] < 1e-6: return p[:1]
    t = np.arange(0, s[-1] + 1e-9, spacing); return np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]

def fuse(per_view, views, merge_px=4.0, vote=2):
    arms = [(vi, np.asarray(a, float)) for vi in views for a in per_view[vi] if len(a) >= 2]
    if not arms: return []
    rs = [resample(a) for _, a in arms]; n = len(arms)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = chamfer(rs[i], rs[j])
    parent = list(range(n))
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if D[i, j] < merge_px: parent[find(i)] = find(j)
    clusters = {}
    for i in range(n): clusters.setdefault(find(i), []).append(i)
    out = []
    for members in clusters.values():
        if len({arms[i][0] for i in members}) < vote: continue
        med = min(members, key=lambda i: D[i, members].sum())
        out.append(arms[med][1])
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["views"]); ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="cpu"); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--models", default="$DSN_REPO/MODELS"); ap.add_argument("--core", default=str(Path(__file__).resolve().parents[1] / "core_snapshot"))
    a = ap.parse_args()
    import torch; from PIL import Image
    torch.set_num_threads(32)
    sys.path.insert(0, a.core)
    from deepstarnoodles.hydra import HydraPredictor, HydraInferConfig
    from deepstarnoodles.noodle_tracer import load_noodle_tracer_checkpoint, resolve_invalid_seed_threshold, trace_arms_noodle_batch
    hydra = HydraPredictor(Path(a.models) / "hydra.pt", HydraInferConfig(device=a.device))
    tracer, params, _, _ = load_noodle_tracer_checkpoint(str(Path(a.models) / "tracer.pt"), device=a.device)
    params = resolve_invalid_seed_threshold(params)
    root = Path(a.labels).parent; rows = [json.loads(l) for l in open(a.labels)]
    out = {}; t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(rows), a.batch):
            b = rows[i:i + a.batch]; imgs = [np.asarray(Image.open(root / r["image"]).convert("RGB")) for r in b]
            batch = [fwd_img(im, v) for im in imgs for v in VIEWS]
            x = hydra.preprocess_batch(batch).to(hydra.device); raw, _ = hydra.predict_tensor_batch(x)
            res = trace_arms_noodle_batch(raw, x, tracer, params)
            for k, r in enumerate(b):
                out[r["uid"]] = [[inv_pts(arm["polyline"], v).round(3).tolist() for arm in res[k * len(VIEWS) + vi]] for vi, v in enumerate(VIEWS)]
            if i % 80 == 0: print(i, round(time.time() - t0), flush=True)
    Path(a.out).write_text(json.dumps(out)); print("done", len(out), round(time.time() - t0))
