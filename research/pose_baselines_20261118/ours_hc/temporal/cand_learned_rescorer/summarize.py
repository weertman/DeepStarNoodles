#!/usr/bin/env python3
"""One-line-per-config tuning log from results/*/metrics.json (harness evaluate.py output).
python summarize.py [--full TAG]  -> results/tuning_log.tsv (+ prints); --full prints all CI'd diffs of one config."""
import argparse, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLIPS = ['flip_i2', 'sleepy_t04A', 'flip_i3_R1W1', 'flip_i9_R3W1', 'sleepy_t04B', 'sleepy_t06C']
PK = ['F1@8', 'F1@4', 'R@8', 'P@8', 'count_absdiff', 'events_per100', 'split_per100', 'merge_per100', 'det_flicker_per100',
      'dup_blink_per100', 'err_tip_jitter_mean']


def star(v):
    return '*' if v.get('sig') else ''


def line(tag, d):
    p = d['pseudo']; a = p['all']; vr = p.get('vs_ref', {})
    cells = [tag, f"{a['F1@8']:.4f}{star(vr.get('F1@8', {}))}", f"{a['F1@4']:.4f}{star(vr.get('F1@4', {}))}", f"{a['R@8']:.4f}",
             f"{a['count_absdiff']:.3f}{star(vr.get('count_absdiff', {}))}", f"{a['events_per100']:.2f}{star(vr.get('events_per100', {}))}",
             f"{a['split_per100'] + a['merge_per100']:.2f}", f"{a['det_flicker_per100']:.2f}", f"{a['dup_blink_per100']:.2f}",
             f"{p['rest']['count_absdiff']:.3f}", f"{p['move']['count_absdiff']:.3f}"]
    for c in CLIPS:
        x = d['clips'].get(c)
        if x is None:
            cells.append('NA'); continue
        v = x.get('vs_ref', {})
        cells.append(f"{x['count_absdiff']:.3f}{star(v.get('count_absdiff', {}))}/{x['events_per100']:.1f}{star(v.get('events_per100', {}))}/{x['count_mean']:.2f}")
    cells.append(d['verdict']['accuracy'] + ' ' + d['verdict']['stability'].split(' (')[0])
    return cells


HDR = ['config', 'F1@8', 'F1@4', 'R@8', '|dn|', 'ev/100', 'spl+mrg', 'detflk', 'dupblk', '|dn|rest', '|dn|move'] + \
      [f'{c} |dn|/ev/n' for c in CLIPS] + ['verdict']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--full'); a = ap.parse_args()
    if a.full:
        d = json.load(open(HERE / 'results' / a.full / 'metrics.json'))
        for k in PK:
            v = d['pseudo']['vs_ref'].get(k)
            if v:
                print(f"pseudo {k:22s} {v['method']:.4f} vs {v['ref']:.4f} diff {v['diff']:+.4f} CI [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]{star(v)}")
        for rg in ('rest', 'move'):
            for k in ('F1@8', 'F1@4', 'count_absdiff', 'events_per100'):
                v = d['pseudo'][f'vs_ref_{rg}'].get(k)
                if v:
                    print(f"pseudo-{rg} {k:17s} {v['method']:.4f} vs {v['ref']:.4f} diff {v['diff']:+.4f} CI [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]{star(v)}")
        for c in CLIPS:
            x = d['clips'].get(c)
            if not x:
                continue
            for k in ('count_absdiff', 'events_per100', 'split_per100', 'merge_per100', 'appear_per100', 'vanish_per100', 'jump_per100', 'tip_mean_srcpx'):
                v = x['vs_ref'][k]
                print(f"{c:13s} {k:15s} {v['method']:.3f} vs {v['ref']:.3f} diff {v['diff']:+.3f} CI [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]{star(v)}")
            print(f"{c:13s} count_mean {x['count_mean']:.2f}  n_tracks {x['n_tracks']}  track_len {x['track_len_mean']:.1f}")
        print(d['summary_line'])
        return
    rows = []
    for m in sorted((HERE / 'results').glob('*/metrics.json'), key=lambda p: p.stat().st_mtime):
        rows.append(line(m.parent.name, json.load(open(m))))
    with open(HERE / 'results' / 'tuning_log.tsv', 'w') as f:
        f.write('\t'.join(HDR) + '\n')
        for r in rows:
            f.write('\t'.join(r) + '\n')
    for r in rows:
        print(' '.join(r))


if __name__ == '__main__':
    main()
