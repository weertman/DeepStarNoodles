"""Paired cluster bootstrap (val split_group_id, 2000 draws) of val F1@8 / F1@4 differences: val_preds_<tag> vs raw."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); import cand  # noqa
from common import match_arms  # noqa
rows = [json.loads(l) for l in open('$CAMPAIGN/data/val.jsonl')]
def per_group(P, tol):
    g = defaultdict(lambda: np.zeros(3))
    for r in rows:
        m = match_arms([np.asarray(d, np.float32) for d in P[r['uid']]], [np.asarray(x, np.float32) for x in r['arms_gt']], tol)
        g[r['split_group_id']] += [m['tp'], m['fp'], m['fn']]
    return g
R = json.load(open(HERE / 'val/val_preds_raw.json')); out = {}
for tag in sys.argv[1:]:
    M = json.load(open(HERE / f'val/val_preds_{tag}.json'))
    for tol in (8.0, 4.0):
        a, b = per_group(M, tol), per_group(R, tol); keys = sorted(a)
        A = np.array([a[k] for k in keys]); B = np.array([b[k] for k in keys])
        f = lambda X: 2 * X[..., 0] / (2 * X[..., 0] + X[..., 1] + X[..., 2])
        rng = np.random.default_rng(20261126); idx = rng.integers(0, len(keys), (2000, len(keys)))
        d = f(A[idx].sum(1)) - f(B[idx].sum(1))
        out[f'{tag}_F1@{int(tol)}'] = dict(diff=round(float(f(A.sum(0)) - f(B.sum(0))), 4), ci=[round(float(x), 4) for x in np.percentile(d, [2.5, 97.5])])
print(json.dumps(out)); json.dump(out, open(HERE / 'val/val_boot.json', 'w'), indent=1)
