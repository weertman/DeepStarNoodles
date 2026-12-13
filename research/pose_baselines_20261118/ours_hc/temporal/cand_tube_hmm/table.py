"""Print one compact row per logged config: python table.py grid [ext twin ...]"""
import json, sys
from pathlib import Path
H = Path(__file__).resolve().parent
f = lambda x: 'NA' if x is None else f'{x:.2f}'
for st in sys.argv[1:]:
    for l in open(H / 'logs' / f'{st}.jsonl'):
        r = json.loads(l); m = r['metrics']; p = m['pseudo']; v = p['vs_ref']; pv = p['prov']; c = m['clips']
        tw = f" tw {int(pv.get('n_twin', 0))}/{f(pv.get('P8_twin'))}" if 'n_twin' in pv else ''
        print(f"{'OK ' if r['ok'] else 'bh ' if r['ok_bh'] else 'BAD'} {r['name']:34s} obj {r['obj']:.3f} dF8 {v['F1@8']['diff']:+.4f} dF4 {v['F1@4']['diff']:+.4f} "
              f"dR8 {v['R@8']['diff']:+.4f} dP8 {v['P@8']['diff']:+.4f} |dn| {p['all']['count_absdiff']:.3f} ev {p['all']['events_per100']:.2f} "
              f"dupb {p['all']['dup_blink_per100']:.2f} low {int(pv.get('n_low', 0))}/{f(pv['P8_low'])} int {int(pv.get('n_interp', 0))}/{f(pv['P8_interp'])} "
              f"rm {int(pv.get('n_removed', 0))}/{f(pv['P8_removed'])}{tw} | flip {c['flip_i2']['count_absdiff']:.3f} {c['flip_i2']['events_per100']:.2f} "
              f"| sl {c['sleepy_t04A']['count_absdiff']:.3f} {c['sleepy_t04A']['events_per100']:.2f} n {c['sleepy_t04A']['count_mean']:.2f}")
