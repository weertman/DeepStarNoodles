#!/usr/bin/env python3
"""Final evaluation of one byte_hyst configuration on everything (pseudo folds A, B, A+B; all 6 clips).

python final.py --name NAME --kw '{...}'
-> runs/NAME/{preds_pseudo.json, preds_clips/, meta.json, local_metrics.json, extras.json, harness_metrics.json}
The harness verdict (evaluate.py, unchanged) is run on the written predictions with --out inside this folder.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse, json, subprocess, sys, time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sweep as S  # noqa: E402
from common import dump_preds, load_arms, CACHE  # noqa: E402

PY = '$PY'


def count_stats(seq_outputs):
    """seq_outputs: list of units, each a list over frames of arm lists. Pooled n, frac_at_mode, same-count and
    identical-to-previous (all polylines equal) fractions."""
    n_all, at_mode, trans, same_n, ident = [], 0, 0, 0, 0
    for fr in seq_outputs:
        n = [len(a) for a in fr]; n_all += n
        mode = Counter(n).most_common(1)[0][0]; at_mode += sum(x == mode for x in n)
        for a, b in zip(fr[:-1], fr[1:]):
            trans += 1; same_n += int(len(a) == len(b))
            ident += int(len(a) == len(b) and len(a) > 0 and all(np.allclose(np.asarray(x), np.asarray(y), atol=1e-6)
                                                                  for x, y in zip(a, b)))
    return dict(n=float(np.mean(n_all)), frac_at_mode=at_mode / len(n_all), same_count_frac=same_n / max(1, trans),
                identical_to_prev_frac=ident / max(1, trans))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--name', required=True); ap.add_argument('--kw', default='{}')
    ap.add_argument('--no_harness', action='store_true')
    a = ap.parse_args(); kw = json.loads(a.kw)
    S.UNITS = S.load_units(S.ALL_CLIPS)
    seqs = sorted(S.SEQ_ROWS); A = [s for s in seqs if S.fold_of(s) == 'A']; B = [s for s in seqs if S.fold_of(s) == 'B']
    od = HERE / 'runs' / a.name; od.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(S.NPROC) as pool:
        out = S.run(kw, pool, set(seqs), S.ALL_CLIPS)
        tp = time.time() - t0
        M = {'kw': kw, 'fold_A': S.score(out, pool, A, S.APPROVED), 'fold_B': S.score(out, pool, B, []),
             'all': S.score(out, pool, seqs, S.ALL_CLIPS)}
    M['proc_wall_s'] = tp
    json.dump(M, open(od / 'local_metrics.json', 'w'), indent=1, default=float)
    # predictions in harness format + per-arm meta
    pp, meta = {}, {}
    for n, (o, _) in out.items():
        frames = [f for nn, ctx, f, _ in S.UNITS if nn == n][0]
        for f, e in zip(frames, o):
            meta[f['uid']] = e['_meta']
        if n in S.SEQ_ROWS:
            pp.update({f['uid']: e for f, e in zip(frames, o)})
        else:
            dump_preds({f['uid']: e for f, e in zip(frames, o)}, od / 'preds_clips' / f'{n}.json')
    dump_preds(pp, od / 'preds_pseudo.json')
    json.dump(meta, open(od / 'meta.json', 'w'), separators=(',', ':'))
    # extras: count statistics vs raw H9, low-score continuation runs
    ex = {}
    ref_p = json.load(open(CACHE / 'h9' / 'pseudo_preds.json'))
    for fold, ss in (('pseudo_all', seqs), ('pseudo_rest', [s for s in seqs if S.SEQ_ROWS[s][0]['regime'] == 'rest']),
                     ('pseudo_move', [s for s in seqs if S.SEQ_ROWS[s][0]['regime'] == 'move'])):
        ex[fold] = {'method': count_stats([[e['arms'] for e in out[s][0]] for s in ss]),
                    'h9': count_stats([[load_arms(ref_p[r['uid']]) for r in S.SEQ_ROWS[s]] for s in ss])}
    for c in S.ALL_CLIPS:
        frames = [f for nn, ctx, f, _ in S.UNITS if nn == c][0]
        ex[c] = {'method': count_stats([[e['arms'] for e in out[c][0]]]), 'h9': count_stats([[f['polys'] for f in frames]])}
        lows = [m for e in out[c][0] for m in e['_meta'] if m['s'] < 0.31]
        tot = sum(len(e['_meta']) for e in out[c][0])
        ex[c]['low_arms'] = len(lows); ex[c]['low_frac'] = len(lows) / max(1, tot)
        ex[c]['low_run_max'] = max([m['low_run'] for m in lows] + [0])
        ex[c]['low_run_hist'] = dict(Counter(int(m['low_run']) for m in lows))
    lowp = [m for s in seqs for e in out[s][0] for m in e['_meta'] if m['s'] < 0.31]
    ex['pseudo_low_run_max'] = max([m['low_run'] for m in lowp] + [0])
    ex['pseudo_low_run_hist'] = dict(Counter(int(m['low_run']) for m in lowp))
    ex['proc_ms_per_frame'] = 1000 * M['all']['proc_s'] / M['all']['proc_frames']
    json.dump(ex, open(od / 'extras.json', 'w'), indent=1, default=float)
    print(S.line(a.name + ' [A]', kw, M['fold_A']))
    print(S.line(a.name + ' [B]', kw, M['fold_B']))
    print(S.line(a.name + ' [all]', kw, M['all']))
    if not a.no_harness:
        cmd = [PY, str(S.H / 'evaluate.py'), '--method', a.name, '--preds_pseudo', str(od / 'preds_pseudo.json'),
               '--preds_clips', str(od / 'preds_clips'), '--out', str(od / 'harness_metrics.json'), '--nproc', '16']
        subprocess.run(cmd, check=True, cwd=str(S.H))


if __name__ == '__main__':
    main()
