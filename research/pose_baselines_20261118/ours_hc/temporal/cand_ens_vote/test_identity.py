"""Self-tests: w=1, theta=0 reproduces raw H9 polylines; own 32-pt Chamfer vs built-in nms_m (sym)."""
import sys, numpy as np, itertools
sys.path.insert(0, '.')
import cand
from api import iter_units
bad = tot = 0; dev = []
for name, ctx, fr in itertools.islice(iter_units('h9', ('pseudo', 'clips'), True), 0, None):
    if ctx['kind'] == 'pseudo' and int(name[1:]) % 10:
        continue
    out = cand.process(fr, ctx, w=1.0, theta=0.0)
    for f, o in zip(fr, out):
        tot += 1
        a = sorted([p.round(2).tolist() for p in f['polys']]); b = sorted([p.round(2).tolist() for p in o])
        if len(a) != len(b) or (len(a) and np.abs(np.array(a) - np.array(b)).max() > 0.02):
            bad += 1
    f = fr[0]; hi = cand.model_cands(f['score'], f['nms_m'], 0.05, 5.0)
    c32 = cand._curves(f['ctrl'][hi], 32); C = cand.chamfer_mat(c32, c32)
    M = f['nms_m'].astype(float); S = 0.5 * (M + M.T)[np.ix_(hi, hi)]
    dev.append(np.abs(C - S)[np.triu_indices(len(hi), 1)].max())
print(f'identity: {bad} of {tot} frames differ; own chamfer vs nms_m sym: max abs dev {max(dev):.3f} px')
