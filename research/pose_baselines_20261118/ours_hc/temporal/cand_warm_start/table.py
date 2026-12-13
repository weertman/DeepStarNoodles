#!/usr/bin/env python3
"""Tuning log table of every warm-start run that has metrics: python table.py [runs/<cfg> ...] > tuning_log.txt"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
CLIPS = ['flip_i2', 'sleepy_t04A', 'flip_i3_R1W1', 'flip_i9_R3W1', 'sleepy_t04B', 'sleepy_t06C']


def d(v, k, nd=3):
    x = v[k]
    return f"{x['diff']:+.{nd}f}{'*' if x['sig'] else ''}"


def main():
    rds = [Path(a) for a in sys.argv[1:]] or sorted({p.parent for p in (HERE / 'runs').glob('*/evalsub.json')} |
                                                     {p.parent for p in (HERE / 'runs').glob('*/metrics.json')})
    print('cfg | pseudo F1@8 (d) F1@4 (d) R@8 (d) |dn| (d) ev/100 (d) dupblk (d) detflk (d) | foldA F1@8 d, F1@4 d, |dn| d, ev d | '
          'foldB same | clips |dn| (d) / ev (d) ... | verdict')
    rds = [r for r in rds if (r / 'evalsub.json').exists() or (r / 'metrics.json').exists()]
    for rd in rds:
        if (rd / 'metrics.json').exists():
            m = json.load(open(rd / 'metrics.json'))
        else:   # sweep: pseudo from evalsub.json (same functions as evaluate.py), clips from metrics_clips.json
            es = json.load(open(rd / 'evalsub.json'))
            mc = json.load(open(rd / 'metrics_clips.json')) if (rd / 'metrics_clips.json').exists() else {'clips': {}, 'verdict': {'stability': 'n/a'}}
            v0 = es['all']['vs_ref']
            loss = [k for k in ('F1@8', 'F1@4') if v0[k]['diff'] < -0.005 and v0[k]['sig']]
            m = {'pseudo': es['all'], 'clips': mc['clips'],
                 'verdict': {'accuracy': ('LOSS(' + ','.join(loss) + ')') if loss else 'ok', 'stability': 'clips:' + mc['verdict']['stability']}}
        ps = m['pseudo']; s = ps['all']; v = ps['vs_ref']
        parts = [rd.name,
                 f"{s['F1@8']:.4f}({d(v, 'F1@8', 4)}) {s['F1@4']:.4f}({d(v, 'F1@4', 4)}) R {s['R@8']:.4f}({d(v, 'R@8', 4)}) "
                 f"|dn| {s['count_absdiff']:.3f}({d(v, 'count_absdiff')}) ev {s['events_per100']:.2f}({d(v, 'events_per100', 2)}) "
                 f"dupblk {s['dup_blink_per100']:.2f}({d(v, 'dup_blink_per100', 2)}) detflk {s['det_flicker_per100']:.2f}({d(v, 'det_flicker_per100', 2)})"]
        es = json.load(open(rd / 'evalsub.json')) if (rd / 'evalsub.json').exists() else {}
        for fo in ('foldA', 'foldB'):
            if fo in es:
                fv = es[fo]['vs_ref']
                parts.append(f"{fo} {d(fv, 'F1@8', 4)} {d(fv, 'F1@4', 4)} {d(fv, 'count_absdiff')} {d(fv, 'events_per100', 2)}")
        cl = []
        for c in CLIPS:
            if c in m['clips']:
                x = m['clips'][c]; vr = x.get('vs_ref', {})
                cl.append(f"{c.split('_')[0][0]}{c.split('_')[1]} {x['count_absdiff']:.3f}({d(vr, 'count_absdiff') if vr else '-'})/"
                          f"{x['events_per100']:.2f}({d(vr, 'events_per100', 2) if vr else '-'})")
        parts.append(' '.join(cl))
        parts.append(f"{m['verdict']['accuracy']} {m['verdict']['stability']}")
        print(' | '.join(parts))


if __name__ == '__main__':
    main()
