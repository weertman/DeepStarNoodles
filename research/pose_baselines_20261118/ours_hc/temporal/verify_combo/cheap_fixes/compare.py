#!/usr/bin/env python3
"""COPY of combo/compare.py reading verify_combo/cheap_fixes/results/. Paired bootstrap of method A vs method B when B is not in harness/cache (evaluate.py --ref only reads cache/):
same harness functions (evaluate.pseudo_units / pseudo_compare / clip_units / clip_compare), both prediction sets
read from cand_ens_vote/results/<name>/. Writes results/<A>/vs_<B>.json and prints a compact table.
python compare.py A B
"""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
H = Path('$CAMPAIGN/ours_hc/temporal/harness')
sys.path.insert(0, str(H))
os.environ.setdefault('OMP_NUM_THREADS', '1')
import evaluate as EV  # noqa: E402
from common import available_clips  # noqa: E402

PK = ['F1@8', 'F1@4', 'R@8', 'count_absdiff', 'events_per100', 'appear_per100', 'vanish_per100', 'split_per100',
      'merge_per100', 'jump_per100', 'det_flicker_per100', 'dup_blink_per100', 'err_tip_jitter_mean']
CK = ['count_absdiff', 'events_per100', 'appear_per100', 'vanish_per100', 'split_per100', 'merge_per100', 'jump_per100']


def cell(v, nd):
    return f"{v['diff']:+.{nd}f} [{v['ci95'][0]:+.{nd}f},{v['ci95'][1]:+.{nd}f}]{'*' if v['sig'] else ''}"


def main():
    a, b = sys.argv[1], sys.argv[2]
    labels = [json.loads(l) for l in open(H / 'pseudo' / 'labels.jsonl')]
    out = {}
    UA, meta = EV.pseudo_units(json.load(open(HERE / 'results' / a / 'preds_pseudo.json')), labels, 16)
    UB, _ = EV.pseudo_units(json.load(open(HERE / 'results' / b / 'preds_pseudo.json')), labels, 16)
    out['pseudo'] = EV.pseudo_compare(UA, UB, meta)
    for rg in ('rest', 'move'):
        k = [i for i, m in enumerate(meta) if m['regime'] == rg]
        out[f'pseudo_{rg}'] = EV.pseudo_compare([UA[i] for i in k], [UB[i] for i in k], [meta[i] for i in k])
    print(f'## {a} - {b}')
    print('pseudo: ' + '; '.join(f'{k} {cell(out["pseudo"][k], 4 if k.startswith(("F1", "R@")) else 3)}' for k in PK))
    with Pool(16) as pool:
        for c in available_clips():
            A = EV.clip_units(json.load(open(HERE / 'results' / a / 'preds_clips' / f'{c}.json')), c, pool)
            B = EV.clip_units(json.load(open(HERE / 'results' / b / 'preds_clips' / f'{c}.json')), c, pool)
            out[c] = EV.clip_compare(A, B, c)
            print(f'{c}: ' + '; '.join(f'{k} {cell(out[c][k], 3)}' for k in CK))
    json.dump(out, open(HERE / 'results' / a / f'vs_{b}.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
