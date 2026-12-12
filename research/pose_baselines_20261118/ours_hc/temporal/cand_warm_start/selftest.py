"""Compare a run's predictions with the harness H9 cache: arm-count mismatches and max coordinate difference."""
import json, sys
from pathlib import Path
import numpy as np
HARN = Path('$CAMPAIGN/ours_hc/temporal/harness')
run = Path(sys.argv[1]); frame0_only = len(sys.argv) > 2 and sys.argv[2] == 'f0'
def cmp(mine, ref, name):
    bad, dmax, n = [], 0.0, 0
    for u, e in mine.items():
        if frame0_only and not (u.endswith('_00') or name != 'pseudo'):
            continue
        a = e['arms'] if isinstance(e, dict) else e; b = ref[u]; n += 1
        if len(a) != len(b):
            bad.append(u); continue
        if a:
            A = np.array(a); B = np.array(b)
            dmax = max(dmax, float(np.abs(A - B).max()))
    print(f'{name}: {n} frames, {len(bad)} count mismatches {bad[:5]}, max |diff| {dmax:.3f} px')
p = run / 'preds_pseudo.json'
if p.exists():
    cmp(json.load(open(p)), json.load(open(HARN / 'cache/h9/pseudo_preds.json')), 'pseudo')
for f in sorted((run / 'preds_clips').glob('*.json')) if (run / 'preds_clips').exists() else []:
    cmp(json.load(open(f)), json.load(open(HARN / 'cache/h9/clips' / f.name)), f.stem)
