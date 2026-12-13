"""Self-test: stack.py with ens w=1, theta=0 (raw H9 candidates) reproduces byte_hyst on raw H9."""
import sys, numpy as np
sys.path.insert(0, '.')
import stack, api
hy = dict(tau_lo=0.2, r=5.0, alpha=0.3)
bad = tot = 0
for name, ctx, fr in api.iter_units('h9', ('clips',), True, clips=['sleepy_t04A', 'flip_i2']):
    a = stack.BH.process([dict(f) for f in fr], ctx, **hy)
    b = stack.process(fr, ctx, ens=dict(w=1.0, theta=0.0), hyst=hy)
    for x, y in zip(a, b):
        tot += 1
        X = sorted(np.round(p, 2).tolist() for p in x['arms']); Y = sorted(np.round(p, 2).tolist() for p in y['arms'])
        if len(X) != len(Y) or (X and np.abs(np.array(X) - np.array(Y)).max() > 0.02):
            bad += 1
print(f'stack identity: {bad} of {tot} frames differ')
