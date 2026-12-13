import json, sys
import numpy as np
from pathlib import Path
a, b = Path(sys.argv[1]), Path(sys.argv[2])
def cmp(pa, pb, tag):
    A, B = json.load(open(pa)), json.load(open(pb))
    assert set(A) == set(B), (tag, len(set(A) ^ set(B)))
    nd = nid = 0; mx = 0.0; narm = 0
    for u in A:
        x, y = A[u], B[u]
        xa = x['arms'] if isinstance(x, dict) else x; ya = y['arms'] if isinstance(y, dict) else y
        narm += len(xa)
        if len(xa) != len(ya): nd += 1; continue
        for p, q in zip(xa, ya):
            p, q = np.asarray(p), np.asarray(q)
            if p.shape != q.shape: nd += 1; break
            mx = max(mx, float(np.abs(p - q).max()) if p.size else 0)
        if isinstance(x, dict) and isinstance(y, dict) and x.get('ids') != y.get('ids'): nid += 1
    print(f'{tag}: frames {len(A)} arms {narm} count-mismatch frames {nd} max|coord diff| {mx:.3g} id-mismatch frames {nid}')
cmp(a / 'preds_pseudo.json', b / 'preds_pseudo.json', 'pseudo')
for f in sorted((a / 'preds_clips').glob('*.json')):
    cmp(f, b / 'preds_clips' / f.name, f.stem)
