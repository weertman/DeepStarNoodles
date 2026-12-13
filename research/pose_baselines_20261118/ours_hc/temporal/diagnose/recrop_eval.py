"""Stability of H9 on flip_i2 with the detector's crop boxes vs temporally smoothed boxes (recrop.py).
-> results/recrop_eval.json. Same linker, same event classes (classify.analyse); paired block bootstrap vs 'orig'."""
import json
from collections import Counter
from multiprocessing import Pool
import numpy as np
from clipdata import Clip, OUT
from classify import analyse, CLASSES
from sweep import run_clip, boot

res = {}
with Pool(24) as pool:
    per = {}
    for v in ['orig', 'smooth_s2', 'smooth_s5']:
        C = Clip('h9', 'flip_i2', cache=OUT / 'cache' / f'recrop_flip_i2_{v}.npz', frames_file=OUT / 'cache' / f'recrop_flip_i2_{v}_frames.jsonl')
        s, p, recs, idx = run_clip(C, pool, C.z['keep'])
        ev = analyse(C, recs, idx)
        per[v] = p
        res[v] = {'stats': {k: round(x, 4) for k, x in s.items()}, 'classes': {c: n for c, n in Counter(e['cls'] for e in ev).items()},
                  'crop_jump_transitions': int(sum(1 for r, t in zip(recs, C.trans)
                                                   if max(abs(C.fr[t]['crop'][k] - C.fr[t + 1]['crop'][k]) for k in ('left', 'top', 'side')) / C.fr[t]['crop']['side'] > 0.05))}
        if v != 'orig':
            res[v]['ci_dn_vs_orig'] = boot(p, per['orig'], 20, 'dn'); res[v]['ci_events_vs_orig'] = boot(p, per['orig'], 20, 'ev')
            res[v]['ci_appear_vanish_vs_orig'] = boot(p, per['orig'], 20, 'av')
        print(v, json.dumps(res[v]), flush=True)
json.dump(res, open(OUT / 'results' / 'recrop_eval.json', 'w'), indent=1)
