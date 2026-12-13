"""Self-test: decoding the candidate tables with p = H9 score and theta = 0.31 must reproduce raw H9 exactly."""
import json, pickle, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from train import decode
from common import CACHE
D = pickle.load(open(HERE / 'feats' / 'pseudo.pkl', 'rb'))
ref = json.load(open(CACHE / 'h9' / 'pseudo_preds.json'))
bad = 0; maxd = 0.0; n = 0
for u in D['units']:
    fr = [dict(f, seq=u['name']) for f in u['frames']]
    ks = decode(fr, [f['s'] for f in fr], 0.31)
    for f, k in zip(fr, ks):
        mine = sorted([c for c, kk in zip(f['c100'], k) if kk], key=lambda c: tuple(np.round(c[0], 1)))
        r = sorted([np.asarray(a) for a in ref[f['uid']]], key=lambda c: tuple(np.round(c[0], 1)))
        n += 1
        if len(mine) != len(r):
            bad += 1; print('mismatch', f['uid'], len(mine), len(r), np.round(np.sort(f['s'])[::-1][:14], 4)); continue
        for a in mine:                     # nearest reference curve
            maxd = max(maxd, min(float(np.abs(a - b).max()) for b in r))
print(f'identity: {n} frames, {bad} count mismatches, max coord diff {maxd:.3f} px')
