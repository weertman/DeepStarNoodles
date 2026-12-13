#!/usr/bin/env python3
"""Event-cause anatomy of a warm-start run on the two approved clips, re-using diagnose/classify.py's rule unchanged
(analyse() imported read-only). The K'-padded internals of the run (runs/<cfg>/int_<clip>.npz) are combined with frame
t's dense maps from diagnose/cache/h9_<clip>.npz (support, anchor_logit: they are the same network maps; temporal
seeding only changes which peaks are read). Padded proposal slots have ctrl far outside the crop and never match.

python classify_ws.py runs/<cfg> [...]   (use 'h9' for the raw-H9 reference)  -> runs/<cfg>/anatomy.json
"""
import json, sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
DIAG = HERE.parent / 'diagnose'
sys.path.insert(0, str(DIAG))
import classify as CL                     # noqa: E402  (read-only)
from clipdata import Clip                 # noqa: E402
from link import transition, stats        # noqa: E402

CLIPS = ('flip_i2', 'sleepy_t04A')


def build(rd, clip):
    z = dict(np.load(rd / f'int_{clip}.npz'))
    h = np.load(DIAG / 'cache' / f'h9_{clip}.npz')
    assert list(z['uids']) == list(h['uids'])
    z['support'] = h['support']; z['anchor_logit'] = h['anchor_logit']; z['nms_m'] = z['nms_m'].astype(np.float32)
    p = rd / f'_cls_{clip}.npz'
    np.savez(p, **z)
    return p


def run(rd, clip):
    if str(rd) == 'h9':
        C = Clip('h9', clip)
    else:
        C = Clip('h9', clip, cache=build(rd, clip))
    idx, arms = C.arms(C.z['keep'])
    with Pool(24) as p:
        recs = p.map(transition, [(arms[t], arms[t + 1], C.side(t)) for t in C.trans], chunksize=4)
    s, kc = stats(arms, C.trans, recs)
    ev = CL.analyse(C, recs, idx)
    tot = float(sum(abs(r['nB'] - r['nA']) for r in recs))
    cls_n = Counter(e['cls'] for e in ev); fl = defaultdict(float)
    for e in ev:
        fl[e['cls']] += e['flicker_share']
    return {'stats': s, 'events': kc, 'n_events': len(ev), 'count_flicker_total': tot,
            'class_events': dict(cls_n), 'class_flicker': {k: round(v, 2) for k, v in fl.items()},
            'class_flicker_share': {k: round(v / tot, 3) if tot else None for k, v in fl.items()}}


def main():
    for a in sys.argv[1:]:
        rd = Path(a) if a != 'h9' else 'h9'
        res = {c: run(rd, c) for c in CLIPS}
        if rd != 'h9':
            json.dump(res, open(rd / 'anatomy.json', 'w'), indent=1, default=float)
            for c in CLIPS:
                (rd / f'_cls_{c}.npz').unlink(missing_ok=True)
        else:
            json.dump(res, open(HERE / 'anatomy_h9_ref.json', 'w'), indent=1, default=float)
        for c in CLIPS:
            r = res[c]
            print(f"{a} {c}: events {r['n_events']} |dn|sum {r['count_flicker_total']:.0f} cls {r['class_events']} "
                  f"flicker {r['class_flicker']}", flush=True)


if __name__ == '__main__':
    main()
