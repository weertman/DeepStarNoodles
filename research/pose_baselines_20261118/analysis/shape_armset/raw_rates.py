"""Raw (not |value - GT|) paired bootstrap for kink / wiggle rates: is a method kinkier than ours?"""
import json, numpy as np
import analyse as A
names = ['R1_kink_per100', 'R1c_kink_per100', 'R2_kink_per100', 'R1_kinkyarm', 'm_R1_kink_per100', 'all_wiggle_per100px', 'm_R1_rate_err', 'm_R2_rate_err', 'pred_cross_per_crop']
D = A.metric_defs()
for n in names:
    b, fn, g, desc = D[n]; D[n] = ('lower', fn, None, desc)
A.metric_defs = lambda: D
out = {}
for s in ('test', 'val'):
    _, vals, raw = A.evaluate(s)
    out[s] = {}
    for n in names:
        out[s][n] = {m: {'value': raw[n][m], 'diff': float(vals[n][m][0] - vals[n]['ours'][0]),
                         'ci95': [float(x) for x in np.percentile((vals[n][m] - vals[n]['ours'])[1:], [2.5, 97.5])]} for m in A.METHODS}
json.dump(out, open('raw_rates.json', 'w'), indent=1)
for n in names:
    print(n, ' | '.join(f"{m[:6]} {out['test'][n][m]['value']:.3g} {out['test'][n][m]['diff']:+.3g}[{out['test'][n][m]['ci95'][0]:+.2g},{out['test'][n][m]['ci95'][1]:+.2g}] v{out['val'][n][m]['diff']:+.2g}" for m in A.METHODS))
