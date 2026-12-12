"""results/sweep_<model>.json -> results/sweep_<model>.txt (stability vs val F1 table)."""
import json, sys
from clipdata import OUT
for m in sys.argv[1:]:
    R = json.load(open(OUT / 'results' / f'sweep_{m}.json'))
    L = [f'{m}: per-frame keep threshold / NMS sweep (default marked *). val F1 at 8/4 px; per clip: arms/frame n, |dn|, events per 100 arm-frames '
         '(a/v = appear+vanish, s/m = split+merge, jump), |dn| and events/100 bootstrap 95% CI of the difference vs default']
    L.append(f"{'setting':22s} {'F1@8':>6s} {'F1@4':>6s} | {'flip n':>6s} {'|dn|':>6s} {'ev/100':>6s} {'dn CI':>16s} | {'sleepy n':>8s} {'|dn|':>6s} {'ev/100':>6s} {'a/v':>5s} {'s/m':>5s} {'jump':>5s} {'dn CI':>16s} {'ev CI':>16s}")
    for r in R:
        if r['mode'] == 'hyst':
            name = f"HYST lo{r['tau'][0]:.2f} hi{r['tau'][1]:.2f}"
            v = f"[{r['val_bounds']['tau_lo']['f1_8']:.3f}-{r['val_bounds']['tau_hi']['f1_8']:.3f}]"; v4 = ''
        else:
            name = f"{'*' if r['default'] else ' '}tau{r['tau']:.2f} {r['mode']} r{r['radius']:.0f}"
            v = f"{r['val']['f1_8']:.4f}"; v4 = f"{r['val']['f1_4']:.4f}"
        f, s = r['flip_i2'], r['sleepy_t04A']
        ev = lambda x: sum(x[f'{k}_per100'] for k in ('appear', 'vanish', 'split', 'merge', 'jump'))
        ci = lambda c: f"[{c[0]:+.2f},{c[1]:+.2f}]"
        L.append(f"{name:22s} {v:>6s} {v4:>6s} | {f['count_mean']:6.2f} {f['count_absdiff']:6.3f} {ev(f):6.2f} {ci(f['ci_dn_vs_default']):>16s} | "
                 f"{s['count_mean']:8.2f} {s['count_absdiff']:6.3f} {ev(s):6.2f} {s['appear_per100'] + s['vanish_per100']:5.2f} "
                 f"{s['split_per100'] + s['merge_per100']:5.2f} {s['jump_per100']:5.2f} {ci(s['ci_dn_vs_default']):>16s} {ci(s['ci_events_vs_default']):>16s}")
    open(OUT / 'results' / f'sweep_{m}.txt', 'w').write('\n'.join(L) + '\n')
