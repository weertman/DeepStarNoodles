#!/usr/bin/env python3
"""Pseudo-video metrics on a subset of sequences (fold A / fold B / first-n), using the harness's own evaluate.py
functions unchanged (eval_seq, pseudo_summary, pseudo_compare vs cache/h9).

Folds: the 160 sequences' split_group_ids, sorted, permuted with numpy default_rng(20261126); the first half of the
groups is fold A (tuning), the rest fold B (held out). Defined here because the harness has no fold field.

python evalsub.py PREDS.json [--fold A|B|all] [--seqs s000,s001] [--json out.json]
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
HARN = Path('$CAMPAIGN/ours_hc/temporal/harness')
sys.path.insert(0, str(HARN))
import evaluate as E   # noqa: E402

LABELS = [json.loads(l) for l in open(HARN / 'pseudo' / 'labels.jsonl')]


def folds():
    g = sorted({r['split_group_id'] for r in LABELS})
    perm = np.random.default_rng(20261126).permutation(len(g))
    A = {g[i] for i in perm[:len(g) // 2]}
    fa = sorted({r['seq'] for r in LABELS if r['split_group_id'] in A})
    fb = sorted({r['seq'] for r in LABELS if r['split_group_id'] not in A})
    return fa, fb


_REF = {}


def units(preds, seqs, nproc=16):
    lab = [r for r in LABELS if r['seq'] in set(seqs)]
    return E.pseudo_units(preds, lab, nproc)


def evaluate(preds, seqs, nproc=16):
    key = tuple(seqs)
    if key not in _REF:
        _REF[key] = units(json.load(open(HARN / 'cache/h9/pseudo_preds.json')), seqs, nproc)[0]
    U, meta = units(preds, seqs, nproc)
    out = {'all': E.pseudo_summary(U, meta), 'vs_ref': E.pseudo_compare(U, _REF[key], meta)}
    for rg in ('rest', 'move'):
        idx = [k for k, m in enumerate(meta) if m['regime'] == rg]
        out[rg] = E.pseudo_summary([U[k] for k in idx], [meta[k] for k in idx])
        out[f'vs_ref_{rg}'] = E.pseudo_compare([U[k] for k in idx], [_REF[key][k] for k in idx], [meta[k] for k in idx])
    return out


def line(r):
    s, v = r['all'], r['vs_ref']
    f = lambda k: f"{v[k]['diff']:+.4f}[{v[k]['ci95'][0]:+.3f},{v[k]['ci95'][1]:+.3f}]{'*' if v[k]['sig'] else ''}"
    return (f"F1@8 {s['F1@8']:.4f} {f('F1@8')} F1@4 {s['F1@4']:.4f} {f('F1@4')} R@8 {s['R@8']:.4f} P@8 {s['P@8']:.4f} "
            f"|dn| {s['count_absdiff']:.3f} {f('count_absdiff')} ev {s['events_per100']:.2f} {f('events_per100')} "
            f"detflk {s['det_flicker_per100']:.2f} dupblk {s['dup_blink_per100']:.2f} tipjit {s['err_tip_jitter_mean']:.2f}")


def evaluate_folds(preds, nproc=16):
    """Units computed once over all 160 sequences; summaries + paired bootstrap vs cache/h9 for all / fold A / fold B
    (the 'all' numbers equal evaluate.py's pseudo block: same functions, same clusters)."""
    seqs = sorted({r['seq'] for r in LABELS})
    if 'all' not in _REF:
        _REF['all'] = units(json.load(open(HARN / 'cache/h9/pseudo_preds.json')), seqs, nproc)[0]
    U, meta = units(preds, seqs, nproc); R = _REF['all']
    fa, fb = folds(); out = {}
    for name, sel in (('all', set(seqs)), ('foldA', set(fa)), ('foldB', set(fb))):
        idx = [k for k, m in enumerate(meta) if m['seq'] in sel]
        r = {'all': E.pseudo_summary([U[k] for k in idx], [meta[k] for k in idx]),
             'vs_ref': E.pseudo_compare([U[k] for k in idx], [R[k] for k in idx], [meta[k] for k in idx])}
        for rg in ('rest', 'move'):
            j = [k for k in idx if meta[k]['regime'] == rg]
            r[rg] = E.pseudo_summary([U[k] for k in j], [meta[k] for k in j])
            r[f'vs_ref_{rg}'] = E.pseudo_compare([U[k] for k in j], [R[k] for k in j], [meta[k] for k in j])
        out[name] = r
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('preds', nargs='+'); ap.add_argument('--fold', default='folds'); ap.add_argument('--seqs')
    ap.add_argument('--json')
    a = ap.parse_args()
    fa, fb = folds()
    for pf in a.preds:
        preds = json.load(open(pf))
        if a.fold == 'folds':
            r = evaluate_folds(preds)
            for k in ('all', 'foldA', 'foldB'):
                print(f'{Path(pf).parent.name} {k} {r[k]["all"]["sequences"]} seqs: ' + line(r[k]), flush=True)
            json.dump(r, open(Path(pf).parent / 'evalsub.json', 'w'), indent=1, default=float)
            continue
        seqs = a.seqs.split(',') if a.seqs else (fa if a.fold == 'A' else fb if a.fold == 'B' else fa + fb)
        seqs = [s for s in seqs if f'{s}_00' in preds]
        r = evaluate(preds, seqs)
        print(f'{Path(pf).parent.name} {len(seqs)} seqs: ' + line(r), flush=True)
        if a.json:
            json.dump(r, open(Path(pf).parent / f'evalsub_{a.json}.json', 'w'), indent=1, default=float)
