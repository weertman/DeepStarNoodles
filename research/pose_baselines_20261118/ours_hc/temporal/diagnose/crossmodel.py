"""For every H9 event arm on sleepy_t04A / flip_i2 (non-jump), does D4 / YOLO output a matching arm (sym Chamfer
<= 8 crop px, same crop coordinates) in the event frame Fe and in the other frame Fo? -> results/crossmodel.json"""
import json
from collections import Counter
import numpy as np
from clipdata import Clip, OUT, ROOT
from link import chamfer, resample

E = json.load(open(OUT / 'results' / 'events_h9_classified.json'))
res = {}
for clip in ['flip_i2', 'sleepy_t04A']:
    C = Clip('h9', clip); uid = [f['uid'] for f in C.fr]
    other = {m: json.load(open(ROOT / 'viz/clips' / clip / 'preds_base' / f'{m}.json')) for m in ('d4', 'yolo_pose')}
    oth = {m: [[resample(np.asarray(p, float), 2.0) for p in P[u]] for u in uid] for m, P in other.items()}
    out = {}
    for kinds in (('appear', 'vanish'), ('split', 'merge')):
        ev = [e for e in E if e['clip'] == clip and e['kind'] in kinds]
        fo_of = lambda e: e['t'] if e['kind'] in ('appear', 'split') else e['t'] + 1
        fe_of = lambda e: e['t'] + 1 if e['kind'] in ('appear', 'split') else e['t']
        r = {}
        for m in oth:
            c = Counter()
            for e in ev:
                Ec = resample(C.curves[fe_of(e), e['k_e']], 2.0)
                has = lambda f: any(chamfer(Ec, q) <= 8 for q in oth[m][f])
                c[('Fe' if has(fe_of(e)) else '-') + '/' + ('Fo' if has(fo_of(e)) else '-')] += 1
            r[m] = dict(c)
        out['+'.join(kinds)] = {'n': len(ev), **r}
    res[clip] = out
    print(clip, json.dumps(out))
json.dump(res, open(OUT / 'results' / 'crossmodel.json', 'w'), indent=1)
