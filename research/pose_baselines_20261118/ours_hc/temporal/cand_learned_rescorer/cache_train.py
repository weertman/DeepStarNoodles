#!/usr/bin/env python3
"""Cache H9 / D4 outputs + internals on the Route A training pseudo-video with the harness cache_models.py logic
(same DiagPredictor snapshot, same pooling and dtypes), writing to cand_learned_rescorer/cache/<method>/.

python cache_train.py --method h9|d4 [--device cuda:0] [--set pseudo_train]
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
HARN = HERE.parent / 'harness'
sys.path.insert(0, str(HARN))
import cache_models as cm  # noqa: E402
from common import dump_preds  # noqa: E402
from diag_predictor_snapshot import DiagPredictor  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True); ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--set', default='pseudo_train'); ap.add_argument('--batch', type=int, default=16)
    a = ap.parse_args()
    torch.cuda.set_device(torch.device(a.device))
    P = DiagPredictor(cm.MODEL_DIRS[a.method], device=a.device)
    d = HERE / a.set
    items = [(r['uid'], str(d / r['image'])) for r in map(json.loads, open(d / 'labels.jsonl'))]
    out = HERE / 'cache' / a.method; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); preds, ints = {}, []
    for b in range(0, len(items), a.batch):
        chunk = items[b:b + a.batch]
        ims = [cm.read_rgb(p) for _, p in chunk]
        polys, internals = P.predict_full(ims)
        for (u, _), pl in zip(chunk, polys):
            preds[u] = pl
        for dd in internals:
            ints.append({k: (cm.pool2(v, 'max') if k in ('anchor_logit', 'tip_logit') else cm.pool2(v, 'mean') if k in ('support', 'centreline') else v)
                         for k, v in dd.items() if k != 'init_ctrl'})
    dump_preds(preds, out / f'{a.set}_preds.json')
    arr = {k: np.stack([x[k] for x in ints]) for k in ints[0]}
    arr['nms_m'] = arr['nms_m'].astype(np.float16); arr['anc'] = arr['anc'].astype(np.float16); arr['hv'] = arr['hv'].astype(np.float16)
    np.savez(out / f'{a.set}_internals.npz', uid=np.array([u for u, _ in items]), **arr)
    print(f'{a.method} {a.set}: {len(items)} frames {time.time() - t0:.0f}s mean arms {np.mean([len(v) for v in preds.values()]):.2f}'
          f' peak mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB', flush=True)


if __name__ == '__main__':
    main()
