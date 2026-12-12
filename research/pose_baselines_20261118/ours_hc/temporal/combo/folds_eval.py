#!/usr/bin/env python3
"""Held-out pseudo-video numbers for the combination (harness functions, paired group bootstrap).

Neither component was re-tuned, but each was tuned on its own fold A:
  byte_hyst fold A   : int(sha1('foldA' + g)) even            (cand_byte_hyst/sweep.py)
  smooth_gap fold A  : int(sha1(g)[:8]) even                  (cand_smooth_gap/runlib.py)
'clean' = sequences in neither fold A (never seen by either component's selection).
Also: displacement check on the real clips (does the smoother move arms away from byte_hyst's own curves?).
Writes combo/results/combo_byte_smooth/folds_eval.json.
"""
import hashlib, json, os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault('OMP_NUM_THREADS', '1')
T = Path('$CAMPAIGN/ours_hc/temporal')
H = T / 'harness'; sys.path.insert(0, str(H))
import evaluate as EV  # noqa: E402
from common import CACHE, available_clips, load_arms, resample, chamfer  # noqa: E402

R = T / 'combo' / 'results'
KEYS = ['F1@8', 'F1@4', 'R@8', 'P@8', 'count_absdiff', 'events_per100', 'split_per100', 'merge_per100',
        'dup_blink_per100', 'err_tip_jitter_mean']


def byteA(g): return int(hashlib.sha1(('foldA' + g).encode()).hexdigest(), 16) % 2 == 0
def smoothA(g): return int(hashlib.sha1(g.encode()).hexdigest()[:8], 16) % 2 == 0


def main():
    labels = [json.loads(l) for l in open(H / 'pseudo' / 'labels.jsonl')]
    U = {}
    for n, p in (('combo', R / 'combo_byte_smooth/preds_pseudo.json'), ('byte', R / 'byte_only_check/preds_pseudo.json'),
                 ('h9', CACHE / 'h9' / 'pseudo_preds.json')):
        U[n], meta = EV.pseudo_units(json.load(open(p)), labels, 16)
    subsets = {'all': lambda m: True, 'byte_foldB': lambda m: not byteA(m['group']),
               'smooth_foldB': lambda m: not smoothA(m['group']),
               'clean': lambda m: not byteA(m['group']) and not smoothA(m['group'])}
    out = {}
    for sn, f in subsets.items():
        k = [i for i, m in enumerate(meta) if f(m)]
        sub = lambda V: [V[i] for i in k]
        mm = [meta[i] for i in k]
        out[sn] = {'n_seq': len(k),
                   'vs_h9': {q: v for q, v in EV.pseudo_compare(sub(U['combo']), sub(U['h9']), mm).items() if q in KEYS},
                   'vs_byte': {q: v for q, v in EV.pseudo_compare(sub(U['combo']), sub(U['byte']), mm).items() if q in KEYS}}
        line = '; '.join(f"{q} {v['diff']:+.4f} [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}]{'*' if v['sig'] else ''}"
                         for q, v in out[sn]['vs_h9'].items())
        print(f'{sn} (n={len(k)}) combo-H9: {line}')
        line = '; '.join(f"{q} {v['diff']:+.4f}{'*' if v['sig'] else ''}" for q, v in out[sn]['vs_byte'].items())
        print(f'{sn} combo-byte: {line}')
    # displacement on clips: each combo arm vs byte arm of the same track position (same frame), symmetric Chamfer
    disp = {}
    for c in available_clips():
        A = json.load(open(R / 'combo_byte_smooth/preds_clips' / f'{c}.json'))
        B = json.load(open(R / 'byte_only_check/preds_clips' / f'{c}.json'))
        d = []
        for uid in A:
            a = [resample(np.asarray(x), 2.0) for x in load_arms(A[uid])]
            b = [resample(np.asarray(x), 2.0) for x in load_arms(B[uid])]
            for x in a:
                d.append(min(chamfer(x, y) for y in b) if b else np.inf)
        d = np.array(d)
        disp[c] = dict(n=len(d), median=float(np.median(d)), p90=float(np.percentile(d, 90)), max=float(d.max()),
                       n_gt8=int((d > 8).sum()), n_gt4=int((d > 4).sum()))
        print(c, disp[c])
    out['displacement_vs_byte_croppx'] = disp
    json.dump(out, open(R / 'combo_byte_smooth' / 'folds_eval.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
