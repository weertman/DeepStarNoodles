#!/usr/bin/env python3
"""Selection-optimism check: per cross-fit fold, F1@8 / F1@4 / |dn| of every Route-B config (from its saved pseudo
predictions). Apply the candidate's own selection rule (both F1 point estimates >= H9, then min |dn|) on one fold and
read the other fold's numbers."""
import json, pickle, sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np
H = Path('$CAMPAIGN/ours_hc/temporal/harness')
C = H.parent / 'cand_learned_rescorer'
sys.path.insert(0, str(H))
from common import match_arms, load_arms  # noqa
rows = [json.loads(l) for l in open(H / 'pseudo/labels.jsonl')]
fold = pickle.load(open(C / 'models/B_causal_nod4_hyst0.2.pkl', 'rb'))['seq_fold']
CFG = ['h9'] + sorted(p.parent.name for p in (C / 'results').glob('B_*/preds_pseudo.json')) + \
      sorted(p.parent.name for p in (C / 'results').glob('EMA*/preds_pseudo.json'))


def job(cfg):
    P = json.load(open(H / 'cache/h9/pseudo_preds.json' if cfg == 'h9' else C / 'results' / cfg / 'preds_pseudo.json'))
    acc = defaultdict(lambda: np.zeros(8))
    prevn = {}
    for r in sorted(rows, key=lambda r: (r['seq'], r['t'])):
        A = load_arms(P[r['uid']]); G = [np.asarray(g) for g in r['arms_gt']]
        m8, m4 = match_arms(A, G, 8.0), match_arms(A, G, 4.0)
        q = fold[r['seq']]; a = acc[q]
        a[:6] += [m8['tp'], m8['fp'], m8['fn'], m4['tp'], m4['fp'], m4['fn']]
        if r['t'] > 0:
            a[6] += abs(len(A) - prevn[r['seq']]); a[7] += 1
        prevn[r['seq']] = len(A)
    out = {}
    for q, a in acc.items():
        f8 = 2 * a[0] / (2 * a[0] + a[1] + a[2]); f4 = 2 * a[3] / (2 * a[3] + a[4] + a[5])
        out[q] = dict(F1_8=f8, F1_4=f4, dn=a[6] / a[7])
    return cfg, out


with Pool(12) as pool:
    R = dict(pool.map(job, CFG))
json.dump(R, open(Path(__file__).parent / 'nested_select.json', 'w'), indent=1)
for cfg in CFG:
    print(f"{cfg:28s} " + ' | '.join(f"f{q}: {R[cfg][q]['F1_8']:.4f} {R[cfg][q]['F1_4']:.4f} {R[cfg][q]['dn']:.3f}" for q in (0, 1)))
for sel, ev in ((0, 1), (1, 0)):
    ok = [c for c in CFG if c.startswith('B_') and R[c][sel]['F1_8'] >= R['h9'][sel]['F1_8'] and R[c][sel]['F1_4'] >= R['h9'][sel]['F1_4']]
    best = min(ok, key=lambda c: R[c][sel]['dn']) if ok else None
    print(f'select on fold {sel}: {best}; on fold {ev}: {R[best][ev]} vs h9 {R["h9"][ev]}' if best else f'fold {sel}: none eligible')
