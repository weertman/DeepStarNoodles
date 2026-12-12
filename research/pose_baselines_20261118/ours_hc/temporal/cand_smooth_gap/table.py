"""Print the sweep log as a compact table (fold A selection columns + all/clip columns)."""
import json, sys
st = sys.argv[1].split(',') if len(sys.argv) > 1 else None
ks = ['mode', 'xform', 'lq_inc', 'W', 'lq_base', 'lq_L', 'lq_theta', 'gamma', 'recon', 'G', 'mincutoff', 'beta', 'sg_win', 'tiphalf', 'K', 'break_jump']
for l in open('$CAMPAIGN/ours_hc/temporal/cand_smooth_gap/logs/sweep.jsonl'):
    r = json.loads(l)
    if st and r['stage'] not in st:
        continue
    c = r['cfg']; p = r['pseudo']; A = p['A']; v = p['A_vs_h9']
    cs = ' '.join(f"{k}={c[k]}" for k in ks if k in c and k not in ('break_jump',) or (k == 'break_jump' and c.get(k) is False))
    s = (f"{r['stage']:6s} {cs:80s} A dF8 {v['F1@8']['diff']:+.4f} dF4 {v['F1@4']['diff']:+.4f} R8 {A['R@8']:.4f} tip {A['err_tip_jitter_mean']:.3f} "
         f"| B dF4 {p['B_vs_h9']['F1@4']['diff']:+.4f} tip {p['B']['err_tip_jitter_mean']:.3f} | all |dn| {p['all']['count_absdiff']:.3f}")
    if 'clips' in r:
        s += ' | tip ' + ' '.join(f"{v_['tip_mean_srcpx']:.2f}" for v_ in r['clips'].values()) + ' |dn| ' + ' '.join(f"{v_['count_absdiff']:.3f}" for v_ in r['clips'].values())
    if r.get('invalid'):
        s += ' INVALID'
    print(s)
