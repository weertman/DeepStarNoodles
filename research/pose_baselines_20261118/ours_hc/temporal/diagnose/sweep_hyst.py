"""Temporal preview only: hysteresis keep (see sweep.hysteresis) at several (tau_lo, tau_hi, NMS radius), H9 and D4.
Val F1 cannot be measured on single frames; reported as the per-frame bounds at (tau_lo, r) and (tau_hi, r).
-> results/sweep_hyst.json, results/sweep_hyst.txt"""
import json
from multiprocessing import Pool
from clipdata import Clip, OUT
from link import CLIPS
from sweep import val_pairs, val_f1, run_clip, hysteresis, boot

rows, L = [], []
with Pool(24) as pool:
    for m in ['h9', 'd4']:
        clips = {c: Clip(m, c) for c in ['flip_i2', 'sleepy_t04A']}
        z, pairs = val_pairs(m)
        t0, r0 = clips['flip_i2'].tau, clips['flip_i2'].nms
        ref = {c: run_clip(C, pool, C.keep()) for c, C in clips.items()}
        grid = [(0.2, t0, r0), (0.2, t0, 8.0), (0.2, t0, 12.0), (0.15, t0, 12.0), (0.25, t0, 12.0), (0.2, 0.35, 12.0), (0.2, 0.4, 12.0)]
        if m == 'd4':
            grid = [(0.15, t0, r0), (0.15, t0, 12.0), (0.2, t0, 12.0), (0.15, 0.31, 12.0)]
        for lo, hi, r in grid:
            row = {'model': m, 'tau_lo': lo, 'tau_hi': hi, 'radius': r, 'val_lo': val_f1(z, pairs, lo, r, 'sym'), 'val_hi': val_f1(z, pairs, hi, r, 'sym')}
            for c, C in clips.items():
                s, per, _, _ = run_clip(C, pool, hysteresis(C, ref[c][2], lo, hi, r, 'sym'))
                row[c] = {**{k: round(v, 4) for k, v in s.items()}, 'ci_dn_vs_default': boot(per, ref[c][1], CLIPS[c]['block'], 'dn'),
                          'ci_events_vs_default': boot(per, ref[c][1], CLIPS[c]['block'], 'ev')}
            rows.append(row)
            f, s = row['flip_i2'], row['sleepy_t04A']
            line = (f"{m} hyst lo {lo:.2f} hi {hi:.2f} r {r:4.1f}  val F1@8 [{row['val_lo']['f1_8']:.4f},{row['val_hi']['f1_8']:.4f}] "
                    f"@4 [{row['val_lo']['f1_4']:.4f},{row['val_hi']['f1_4']:.4f}] | flip n {f['count_mean']:.2f} |dn| {f['count_absdiff']:.3f} "
                    f"{f['ci_dn_vs_default']} ev {f['events_total']} | sleepy n {s['count_mean']:.2f} |dn| {s['count_absdiff']:.3f} "
                    f"{s['ci_dn_vs_default']} ev {s['events_total']} {s['ci_events_vs_default']}")
            L.append(line); print(line, flush=True)
json.dump(rows, open(OUT / 'results' / 'sweep_hyst.json', 'w'), indent=1)
open(OUT / 'results' / 'sweep_hyst.txt', 'w').write('\n'.join(L) + '\n')
