#!/usr/bin/env python3
"""Route A train/test shift: H9 candidate score histograms and positive rate per score bin, train-crop pseudo vs
val pseudo (candidates = score >= 0.08 after NMS 5 px; positive = y8). Writes results/shift.json + prints a table."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from train import load_set, h9_metrics  # noqa: E402
bins = [0.08, 0.2, 0.25, 0.31, 0.35, 0.45, 0.6, 0.8, 0.9, 1.0001]
out = {}
for name in ('pseudo_train', 'pseudo'):
    D = load_set(name); fr = D['frames']
    s = np.concatenate([f['s'] for f in fr]); y = np.concatenate([f['y8'] for f in fr])
    h, _ = np.histogram(s, bins); b = np.digitize(s, bins) - 1
    m = h9_metrics(fr)
    out[name] = dict(frames=len(fr), cand_per_frame=len(s) / len(fr), kept_per_frame=float((s >= 0.31).sum() / len(fr)),
                     gt_per_frame=float(np.mean([f['ngt'] for f in fr])), frac_per_bin=(h / h.sum()).tolist(),
                     pos_rate_per_bin=[float(y[b == i].mean()) if (b == i).any() else None for i in range(len(bins) - 1)],
                     median_score=float(np.median(s)), h9_F1_8=m[8.0]['F1'], h9_F1_4=m[4.0]['F1'], h9_R_8=m[8.0]['R'])
out['bins'] = bins
json.dump(out, open(HERE / 'results' / 'shift.json', 'w'), indent=1)
print('bin        ' + '  '.join(f'{bins[i]:.2f}-{bins[i+1]:.2f}' for i in range(len(bins) - 1)))
for n in ('pseudo_train', 'pseudo'):
    o = out[n]
    print(f"{n:12s} frac " + ' '.join(f'{v:9.3f}' for v in o['frac_per_bin']))
    print(f"{n:12s} pos  " + ' '.join(('      NA' if v is None else f'{v:9.3f}') for v in o['pos_rate_per_bin']))
    print(f"{n}: H9 F1@8 {o['h9_F1_8']:.4f} F1@4 {o['h9_F1_4']:.4f} R@8 {o['h9_R_8']:.4f} cand/frame {o['cand_per_frame']:.1f} kept {o['kept_per_frame']:.2f} gt {o['gt_per_frame']:.2f}")
