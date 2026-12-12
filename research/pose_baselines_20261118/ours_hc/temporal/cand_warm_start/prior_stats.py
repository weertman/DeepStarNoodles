#!/usr/bin/env python3
"""Prior-derived arm statistics of a warm-start run (evaluation only; reads the pseudo GT like evaluate.py does).

python pstats.py runs/<cfg> [...]  -> runs/<cfg>/prior_stats.json + one line per run
  prior_frac (pseudo, per regime, per clip), precision @8/@4 of prior-derived vs fresh arms (paper matcher, pseudo),
  per source family, injection-age histogram, reset reasons.
"""
import json, sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np
HARN = Path('$CAMPAIGN/ours_hc/temporal/harness')
sys.path.insert(0, str(HARN))
from common import load_arms, match_arms  # noqa: E402

LAB = {r['uid']: r for r in map(json.loads, open(HARN / 'pseudo' / 'labels.jsonl'))}


def frame(args):
    uid, arms, src = args
    r = LAB[uid]; G = [np.asarray(g, float) for g in r['arms_gt']]; P = load_arms(arms)
    out = []
    for tol in (8.0, 4.0):
        m = match_arms(P, G, tol); hit = {i for i, _, _ in m['matches']}
        out.append([int(i in hit) for i in range(len(P))])
    return uid, r['regime'], r['source_family'], src, out[0], out[1]


def main():
    for rd in map(Path, sys.argv[1:]):
        meta = json.load(open(rd / 'meta.json'))
        preds = json.load(open(rd / 'preds_pseudo.json'))
        jobs = [(u, preds[u]['arms'], meta[u]['src']) for u in preds]
        ageof = {u: meta[u]['age'] for u in preds}
        abin = lambda a: '0' if a == 0 else '1' if a == 1 else '2-3' if a <= 3 else '4-7' if a <= 7 else '8-15' if a <= 15 else '16+'
        with Pool(24) as p:
            R = p.map(frame, jobs, chunksize=64)
        acc = defaultdict(lambda: np.zeros(4))   # key -> [n, tp8, tp4, frames]
        for uid, rg, fam, src, h8, h4 in R:
            for s, a, b, ag in zip(src, h8, h4, ageof[uid]):
                for k in (f'all|{s}', f'{rg}|{s}', f'fam:{fam}|{s}', f'age:{abin(ag)}|{s}'):
                    acc[k] += [1, a, b, 0]
        res = {'pseudo': {k: dict(n=int(v[0]), P8=round(v[1] / v[0], 4) if v[0] else None, P4=round(v[2] / v[0], 4) if v[0] else None)
                          for k, v in sorted(acc.items())}}
        tot = defaultdict(lambda: [0, 0])
        ages = Counter(); resets = Counter()
        for u, m in meta.items():
            key = 'pseudo' if u not in LAB else 'pseudo'
            if u in LAB:
                key = 'pseudo_' + LAB[u]['regime']
            else:
                key = u.rsplit('_', 1)[0]
            tot[key][0] += len(m['src']); tot[key][1] += sum(m['src'])
            for s, a in zip(m['src'], m['age']):
                if s:
                    ages[(key.startswith('pseudo'), min(a, 50))] += 1
            if m['reset'] not in ('', 'start', 'off'):
                resets[(key, m['reset'])] += 1
        res['prior_frac'] = {k: dict(arms=v[0], prior=v[1], frac=round(v[1] / max(v[0], 1), 4)) for k, v in sorted(tot.items())}
        for which, flag in (('pseudo', True), ('clips', False)):
            a = np.array(sorted([(k[1], n) for k, n in ages.items() if k[0] == flag]))
            if len(a):
                vals = np.repeat(a[:, 0], a[:, 1])
                res[f'age_{which}'] = dict(n=int(len(vals)), median=float(np.median(vals)), p90=float(np.percentile(vals, 90)),
                                           max_capped50=int(vals.max()), hist={int(k): int(n) for k, n in a})
        res['resets'] = {f'{k[0]}:{k[1]}': n for k, n in sorted(resets.items())}
        json.dump(res, open(rd / 'prior_stats.json', 'w'), indent=1)
        pa, fr = res['pseudo'].get('all|1', {}), res['pseudo'].get('all|0', {})
        print(f"{rd.name}: prior arms {pa.get('n', 0)} P8 {pa.get('P8')} P4 {pa.get('P4')} | fresh P8 {fr.get('P8')} P4 {fr.get('P4')} | "
              f"frac " + ' '.join(f"{k}:{v['frac']}" for k, v in res['prior_frac'].items()), flush=True)


if __name__ == '__main__':
    main()
