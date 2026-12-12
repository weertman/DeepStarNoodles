"""Run H9 / D4 through DiagPredictor on both clips and on val; cache internals; check outputs vs preds_base.

python run_cache.py --model h9|d4 [--batch 8]
-> cache/<model>_<split>.npz  (uids + stacked internals, see diag_predictor.py)
   cache/<model>_<split>_polys.json  ({uid: kept polylines}, the wrapper's output)
   results/check_<model>.json  (wrapper vs original predict() vs preds_base/<model>.json)
"""
import argparse, json, time
from pathlib import Path
import numpy as np
from PIL import Image
from diag_predictor import DiagPredictor, H9_DIR, D4_DIR

ROOT = Path('$CAMPAIGN')
OUT = ROOT / 'ours_hc/temporal/diagnose'
ap = argparse.ArgumentParser(); ap.add_argument('--model', default='h9'); ap.add_argument('--batch', type=int, default=8)
a = ap.parse_args()
P = DiagPredictor(H9_DIR if a.model == 'h9' else D4_DIR, device='cuda')


def items(split):
    if split == 'val':
        rows = [json.loads(l) for l in open(ROOT / 'data/val.jsonl')]
        return [(r['uid'], ROOT / 'data' / r['image']) for r in rows]
    base = ROOT / 'viz/clips' / split
    fr = [json.loads(l) for l in open(base / 'frames.jsonl')]
    return [(f['uid'], base / f['image']) for f in fr if f['detected']]


def cmp(A, B):
    """A, B: {uid: [polylines]} -> n frames with count mismatch, max abs point diff over count-matched frames."""
    nmis, mx = 0, 0.0
    for u in A:
        x, y = A[u], B[u]
        if len(x) != len(y):
            nmis += 1; continue
        for p, q in zip(x, y):
            mx = max(mx, float(np.abs(np.asarray(p) - np.asarray(q)).max()))
    return {'frames': len(A), 'count_mismatch_frames': nmis, 'max_abs_px': round(mx, 5)}


check = {}
for split in ['flip_i2', 'sleepy_t04A', 'val']:
    it = items(split); t0 = time.time()
    polys, orig, ints = {}, {}, []
    for i in range(0, len(it), a.batch):
        b = it[i:i + a.batch]
        ims = [np.asarray(Image.open(p).convert('RGB')) for _, p in b]
        pl, inn = P.predict_full(ims)
        po = P.predict(ims)
        for (u, _), x, y in zip(b, pl, po):
            polys[u] = [np.asarray(q).round(3).tolist() for q in x]
            orig[u] = [np.asarray(q).round(3).tolist() for q in y]
        ints += inn
    keys = ints[0].keys()
    np.savez_compressed(OUT / 'cache' / f'{a.model}_{split}.npz', uids=np.array([u for u, _ in it]),
                        **{k: np.stack([d[k] for d in ints]) for k in keys}, tau=P.base.tau, nms=P.base.nms)
    json.dump(polys, open(OUT / 'cache' / f'{a.model}_{split}_polys.json', 'w'))
    c = {'wrapper_vs_original_predict': cmp(polys, orig)}
    ref = (ROOT / 'viz/clips' / split / 'preds_base' / f'{a.model}.json') if split != 'val' else \
          ((H9_DIR if a.model == 'h9' else D4_DIR) / 'val_preds.json')
    if ref.exists():
        R = json.load(open(ref))
        R = R.get('predictions', R) if isinstance(R, dict) else R
        c['wrapper_vs_reference'] = {'reference': str(ref), **cmp(polys, R)}
    check[split] = c
    print(split, round(time.time() - t0, 1), 's', json.dumps(c), flush=True)
json.dump(check, open(OUT / 'results' / f'check_{a.model}.json', 'w'), indent=1)
