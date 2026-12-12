"""Flip clip: the juvenile has 7 arms throughout, so |n - 7| is a label-free count error. Block bootstrap (10 s blocks)."""
import json, numpy as np
from common import OUT, METHODS, OTHERS, SEED, NBOOT
S = np.load(OUT / 'results' / 'series_flip_i2.npz')
F = len(S['time_s']); blk = np.arange(F) // 20; nB = blk.max() + 1
rng = np.random.default_rng(SEED)
W = np.stack([np.bincount(rng.integers(0, nB, nB), minlength=nB) for _ in range(NBOOT)]).astype(float)
N = np.bincount(blk, minlength=nB).astype(float)
out = {}
for metric, fn in [('frac_eq7', lambda n: (n == 7).astype(float)), ('abs_err7', lambda n: np.abs(n - 7.0)),
                   ('frac_over7', lambda n: (n > 7).astype(float)), ('frac_under7', lambda n: (n < 7).astype(float))]:
    vo = fn(S['ours__n']); So = np.bincount(blk, vo, nB)
    out[metric] = {'ours': float(vo.mean())}
    for m in OTHERS:
        vm = fn(S[f'{m}__n']); Sm = np.bincount(blk, vm, nB)
        d = (W @ Sm - W @ So) / (W @ N)
        out[metric][m] = {'value': round(float(vm.mean()), 4), 'diff': round(float(vm.mean() - vo.mean()), 4),
                          'ci95': [round(float(x), 4) for x in np.percentile(d, [2.5, 97.5])]}
json.dump(out, open(OUT / 'results' / 'flip_count7.json', 'w'), indent=1)
print(json.dumps(out, indent=0))
