"""Collect the final harness metrics + extra metrics into results/summary_tables.md (pasted into RESULT.md)."""
import json
from pathlib import Path
R = Path('$CAMPAIGN/ours_hc/temporal/cand_smooth_gap/results')
H = json.load(open('$CAMPAIGN/ours_hc/temporal/harness/results/h9/metrics.json'))
NAMES = ['smooth_gap_rts_W3_G2', 'smooth_rts_W3', 'smooth_oneeuro_causal', 'smooth_rts_specICP']
CL = ['flip_i2', 'flip_i3_R1W1', 'flip_i9_R3W1', 'sleepy_t04A', 'sleepy_t04B', 'sleepy_t06C']
f = lambda v, nd=4: f"{v:.{nd}f}"
def d(b, nd=4, star=True):
    return f"{b['diff']:+.{nd}f} [{b['ci95'][0]:+.{nd}f}, {b['ci95'][1]:+.{nd}f}]{'*' if b['sig'] and star else ''}"
out = []
out.append('### Pseudo-video (160 seq x 32 frames), method - H9 with paired cluster-bootstrap 95% CI (* = excludes 0)\n')
out.append('| method | F1@8 | dF1@8 | F1@4 | dF1@4 | R@8 | dR@8 | P@8 | \\|dn\\| | d\\|dn\\| | events/100 | d events | tip-err jitter px | d tip jitter | det-flicker | dup-blink | idsw_own |')
out.append('|---|' + '---|' * 16)
s = H['pseudo']['all']
out.append(f"| H9 raw | {f(s['F1@8'])} | | {f(s['F1@4'])} | | {f(s['R@8'])} | | {f(s['P@8'])} | {f(s['count_absdiff'],3)} | | {f(s['events_per100'],2)} | | {f(s['err_tip_jitter_mean'],3)} | | {f(s['det_flicker_per100'],2)} | {f(s['dup_blink_per100'],2)} | |")
for n in NAMES:
    m = json.load(open(R / n / 'metrics.json')); s = m['pseudo']['all']; v = m['pseudo']['vs_ref']
    out.append(f"| {n} | {f(s['F1@8'])} | {d(v['F1@8'])} | {f(s['F1@4'])} | {d(v['F1@4'])} | {f(s['R@8'])} | {d(v['R@8'])} | {f(s['P@8'])} | {f(s['count_absdiff'],3)} | {d(v['count_absdiff'],3)} | {f(s['events_per100'],2)} | {d(v['events_per100'],2)} | {f(s['err_tip_jitter_mean'],3)} | {d(v['err_tip_jitter_mean'],3)} | {f(s['det_flicker_per100'],2)} | {f(s['dup_blink_per100'],2)} | {s['idsw_own_per100'] and f(s['idsw_own_per100'],2)} |")
out.append('\nBy regime (rest / move): F1@8, F1@4, |dn|, events/100, tip-err jitter, base-err jitter\n')
out.append('| method | rest F1@8 | rest F1@4 | rest \\|dn\\| | rest ev | rest tipjit | rest basejit | move F1@8 | move F1@4 | move \\|dn\\| | move ev | move tipjit | move basejit |')
out.append('|---|' + '---|' * 12)
for n in ['h9'] + NAMES:
    m = H if n == 'h9' else json.load(open(R / n / 'metrics.json'))
    row = [n]
    for rg in ('rest', 'move'):
        s = m['pseudo'][rg]
        row += [f(s['F1@8']), f(s['F1@4']), f(s['count_absdiff'], 3), f(s['events_per100'], 2), f(s['err_tip_jitter_mean'], 3), f(s['err_base_jitter_mean'], 3)]
    out.append('| ' + ' | '.join(row) + ' |')
out.append('\nRegime CIs (method - H9): dF1@4 rest / move, d tip jitter rest / move\n')
for n in NAMES:
    m = json.load(open(R / n / 'metrics.json'))
    out.append(f"- {n}: dF1@8 rest {d(m['pseudo']['vs_ref_rest']['F1@8'])}, move {d(m['pseudo']['vs_ref_move']['F1@8'])}; dF1@4 rest {d(m['pseudo']['vs_ref_rest']['F1@4'])}, move {d(m['pseudo']['vs_ref_move']['F1@4'])}; tip jitter rest {d(m['pseudo']['vs_ref_rest']['err_tip_jitter_mean'],3)}, move {d(m['pseudo']['vs_ref_move']['err_tip_jitter_mean'],3)}; |dn| rest {d(m['pseudo']['vs_ref_rest']['count_absdiff'],3)}, move {d(m['pseudo']['vs_ref_move']['count_absdiff'],3)}")
out.append('\n### Real clips (harness linker), method value and method - H9 with block-bootstrap 95% CI\n')
for n in NAMES:
    m = json.load(open(R / n / 'metrics.json'))
    out.append(f'\n**{n}**\n')
    out.append('| clip | \\|dn\\| (H9) | d\\|dn\\| | events/100 (H9) | d events | split+merge (H9) | appear+vanish (H9) | jump (H9) | d jump | res tip src px (H9) | d tip | res base (H9) | count mean (H9) |')
    out.append('|---|' + '---|' * 12)
    for c in CL:
        a = m['clips'][c]; h = H['clips'][c]; v = a['vs_ref']
        out.append(f"| {c} | {f(a['count_absdiff'],3)} ({f(h['count_absdiff'],3)}) | {d(v['count_absdiff'],3)} | {f(a['events_per100'],2)} ({f(h['events_per100'],2)}) | {d(v['events_per100'],2)} | "
                   f"{f(a['split_per100']+a['merge_per100'],2)} ({f(h['split_per100']+h['merge_per100'],2)}) | {f(a['appear_per100']+a['vanish_per100'],2)} ({f(h['appear_per100']+h['vanish_per100'],2)}) | "
                   f"{f(a['jump_per100'],2)} ({f(h['jump_per100'],2)}) | {d(v['jump_per100'],2)} | {f(a['tip_mean_srcpx'],2)} ({f(h['tip_mean_srcpx'],2)}) | {d(v['tip_mean_srcpx'],2)} | {f(a['base_mean_srcpx'],2)} ({f(h['base_mean_srcpx'],2)}) | {f(a['count_mean'],2)} ({f(h['count_mean'],2)}) |")
out.append('\n### Extra clip jitter (own ICP linker on the output, src px; block bootstrap 500 resamples)\n')
for n in NAMES:
    e = json.load(open(R / n / 'final_report.json'))['clips_extra']
    out.append(f'\n**{n}**\n')
    out.append('| clip | tip median (H9) | rel | tip p90 (H9) | rel | dlen p90 (H9) | rel | tip accel mean (H9) | rel |')
    out.append('|---|' + '---|' * 9)
    for c in CL:
        x = e[c]; mm, hh, vv = x['method'], x['h9'], x['vs_h9']
        cell = lambda k, km: f"{mm[km]:.2f} ({hh[km]:.2f}) | {100*vv[k]['rel']:+.0f}% [{vv[k]['ci95'][0]:+.2f}, {vv[k]['ci95'][1]:+.2f}]{'*' if vv[k]['sig'] else ''}"
        out.append(f"| {c} | {cell('tip_median','tip_median')} | {cell('tip_p90','tip_p90')} | {cell('dlen_p90','dlen_p90')} | {cell('acc_mean','acc_mean')} |")
    fl = [e[c]['vs_h9']['tip_median']['rel'] for c in CL if c.startswith('flip')]; sl = [e[c]['vs_h9']['tip_median']['rel'] for c in CL if c.startswith('sleepy')]
    out.append(f"\nsleepy/flip ratio of relative tip-median reduction: {sum(sl)/len(sl):.3f} / {sum(fl)/len(fl):.3f} = {(sum(sl)/len(sl))/(sum(fl)/len(fl)):.2f}")
    rep = json.load(open(R / n / 'final_report.json'))
    if rep.get('pseudo_gapfill', {}).get('n'):
        out.append(f"\npseudo gap-filled arms: {rep['pseudo_gapfill']}")
    if rep.get('reverse_agreement'):
        out.append(f"\nforward vs time-reversed: " + '; '.join(f"{k}: |dn| {v['count_absdiff']:.3f}, Chamfer mean {v['chamfer_mean']:.3f} p90 {v['chamfer_p90']:.3f}" for k, v in rep['reverse_agreement'].items()))
    out.append(f"\nharness: `{rep['harness_summary']}`")
open(R / 'summary_tables.md', 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
