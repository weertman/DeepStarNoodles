#!/usr/bin/env python3
"""Cache per-frame model outputs (+ internals for the fused family) so temporal candidates never re-run a network.

python cache_models.py --method h9|d4|yolo_pose --sets val,pseudo,pseudo_clean0,clips [--device cuda:1] [--batch 16]

Writes cache/<method>/<set>_preds.json ({uid: [polyline (100x2, crop px, base->tip)]}; clips: cache/<method>/clips/<clip>.json,
a ready --preds_clips directory) for every set, and for h9 / d4
cache/<method>/<set>_internals.npz (clips: clips/<clip>_internals.npz) with per-frame arrays stacked in uid order (key 'uid'):
  ctrl (F,64,10,2) f32 final control points (polyline = basis(n) @ ctrl, see api.basis);  score (F,64) f32 keep prob;
  keep_tau / keep (F,64) bool (threshold / after built-in NMS = the cached polylines);  supp_by (F,64) i16 (NMS
  suppressor index, -1);  rank (F,64) i16;  anc (F,64,2) f16 seed px;  hv (F,64) f16 seed logit;  ptype (F,64) i8
  (0 anchor peak, 1 tip peak);  nms_m (F,64,64) f16 one-sided mean NN distance i->j (32-pt curves);
  anchor_logit / tip_logit (F,64,64) f16 (2x2 max-pooled from 128);  support / centreline (F,64,64) f16 (2x2 mean
  of sigmoid).  Proposals 0-47 are anchor-heatmap peaks, 48-63 tip-heatmap peaks.
Internals come from the diagnosis agent's wrapper (ours_hc/temporal/diagnose/diag_predictor.py; frozen copy in
diag_predictor_snapshot.py, eager forward = the original Predictor without CUDA graphs).
Sets: val (478 labelled crops, sanity), pseudo / pseudo_clean0 (pseudo-video frames), clip_<name> for each
available clip ('clips' expands to all).
"""
import argparse, importlib.util, json, sys, time
from pathlib import Path
import numpy as np, cv2, torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import ROOT, CACHE, CLIP_DIRS, available_clips, clip_frames, dump_preds  # noqa: E402

DIAG = ROOT / 'ours_hc' / 'temporal' / 'diagnose'
MODEL_DIRS = {'h9': ROOT / 'ours_hc/fused/ssl/best', 'd4': ROOT / 'ours_hc/fused/distill/best'}


def set_items(name):
    """-> list of (uid, absolute image path)."""
    if name == 'val':
        return [(r['uid'], str(ROOT / 'data' / r['image'])) for r in map(json.loads, open(ROOT / 'data' / 'val.jsonl'))]
    if name.startswith('pseudo'):
        d = HERE / name
        return [(r['uid'], str(d / r['image'])) for r in map(json.loads, open(d / 'labels.jsonl'))]
    if name.startswith('clip_'):
        return [(f['uid'], f['image_abs']) for f in clip_frames(name[5:])]
    raise ValueError(name)


def read_rgb(p):
    if p.endswith('.jpg'):
        return cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return np.asarray(Image.open(p).convert('RGB'))


def pool2(x, mode):
    x = x.astype(np.float32).reshape(x.shape[0] // 2, 2, x.shape[1] // 2, 2)
    return (x.max((1, 3)) if mode == 'max' else x.mean((1, 3))).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True); ap.add_argument('--sets', default='val,pseudo,clips')
    ap.add_argument('--device', default='cuda:1'); ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()
    sets = []
    for s in a.sets.split(','):
        sets += [f'clip_{c}' for c in available_clips()] if s == 'clips' else [s]
    torch.cuda.set_device(torch.device(a.device))
    if a.method in MODEL_DIRS:
        from diag_predictor_snapshot import DiagPredictor   # frozen copy of diagnose/diag_predictor.py
        P = DiagPredictor(MODEL_DIRS[a.method], device=a.device)
        run = lambda ims: P.predict_full(ims)
    elif a.method == 'yolo_pose':
        md = ROOT / 'methods' / 'yolo_pose' / 'final'
        spec = importlib.util.spec_from_file_location('yolo_pred', md / 'predictor.py')
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        cfg = json.loads((md / 'config_base.json').read_text())   # 'base' = one model, one pass (as the paper / preds_base)
        P = mod.Predictor(a.device, **cfg)
        run = lambda ims: (P.predict(ims), None)
    else:
        raise SystemExit('unknown method')
    out = CACHE / a.method; out.mkdir(parents=True, exist_ok=True)
    for s in sets:
        pj = out / 'clips' / f'{s[5:]}.json' if s.startswith('clip_') else out / f'{s}_preds.json'
        if pj.exists() and not a.overwrite:
            print(s, 'cached, skip', flush=True); continue
        items = set_items(s); t0 = time.time()
        preds, ints = {}, []
        for b in range(0, len(items), a.batch):
            chunk = items[b:b + a.batch]
            ims = [read_rgb(p) for _, p in chunk]
            assert all(im.shape == (512, 512, 3) for im in ims)
            polys, internals = run(ims)
            for (u, _), pl in zip(chunk, polys):
                preds[u] = pl
            if internals is not None:
                for d in internals:
                    ints.append({k: (pool2(v, 'max') if k in ('anchor_logit', 'tip_logit') else pool2(v, 'mean') if k in ('support', 'centreline') else v)
                                 for k, v in d.items() if k != 'init_ctrl'})
        dump_preds(preds, pj)
        if ints:
            arr = {k: np.stack([d[k] for d in ints]) for k in ints[0]}
            arr['nms_m'] = arr['nms_m'].astype(np.float16); arr['anc'] = arr['anc'].astype(np.float16)
            arr['hv'] = arr['hv'].astype(np.float16)
            ip = out / 'clips' / f'{s[5:]}_internals.npz' if s.startswith('clip_') else out / f'{s}_internals.npz'
            np.savez(ip, uid=np.array([u for u, _ in items]), **arr)
        n = np.mean([len(v) for v in preds.values()])
        print(f'{a.method} {s}: {len(items)} frames {time.time() - t0:.0f}s mean arms {n:.2f}', flush=True)


if __name__ == '__main__':
    main()
