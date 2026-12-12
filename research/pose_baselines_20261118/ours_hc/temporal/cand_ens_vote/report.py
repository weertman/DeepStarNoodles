#!/usr/bin/env python3
"""Compact tables of harness metrics (method vs H9 with paired bootstrap CIs) for results/<name>/metrics.json.
python report.py NAME [NAME ...] [--vs REF_RESULTS_NAME]  (default ref = raw H9 as stored by evaluate.py)"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PK = ['F1@8', 'F1@4', 'R@8', 'P@8', 'count_absdiff', 'events_per100', 'appear_per100', 'vanish_per100', 'split_per100',
      'merge_per100', 'jump_per100', 'det_flicker_per100', 'dup_blink_per100', 'err_tip_jitter_mean', 'idsw_linker_per100']
CK = ['count_absdiff', 'events_per100', 'appear_per100', 'vanish_per100', 'split_per100', 'merge_per100', 'jump_per100',
      'tip_mean_srcpx']


def cell(v, nd=3):
    s = '*' if v['sig'] else ''
    return f"{v['method']:.{nd}f} ({v['diff']:+.{nd}f} [{v['ci95'][0]:+.{nd}f},{v['ci95'][1]:+.{nd}f}]){s}"


def main():
    for name in sys.argv[1:]:
        d = json.load(open(HERE / 'results' / name / 'metrics.json'))
        print(f'## {name}\n{d["summary_line"]}\n')
        for part in ('vs_ref', 'vs_ref_rest', 'vs_ref_move'):
            v = d['pseudo'][part]
            print(f'pseudo {part}: ' + '; '.join(f'{k} {cell(v[k], 4 if k.startswith(("F1", "R@", "P@")) else 3)}' for k in PK if k in v))
        print('pseudo all count_mae %.3f (ref n/a)' % d['pseudo']['all']['count_mae'])
        for c, cd in d['clips'].items():
            v = cd['vs_ref']
            print(f'{c}: n/frame {cd["count_mean"]:.2f}; ' + '; '.join(f'{k} {cell(v[k], 3)}' for k in CK if k in v))
        print()


if __name__ == '__main__':
    main()
