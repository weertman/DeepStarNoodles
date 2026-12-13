#!/usr/bin/env python3
"""Route A training video: harness build_pseudo.py run unchanged on TRAIN crops (thin wrapper; build_pseudo has no
split argument). Only the source rows / index csv, the seed (20261127) and the output folder differ; the scene model,
regimes, nuisance mix, stratified selection and renderer are build_pseudo's own functions.

python build_pseudo_train.py [--nseq 200] [--T 16] [--out pseudo_train]
"""
import argparse, csv, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
HARN = HERE.parent / 'harness'
sys.path.insert(0, str(HARN))
import build_pseudo as bp  # noqa: E402

SEED = 20261127


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nseq', type=int, default=200); ap.add_argument('--T', type=int, default=16)
    ap.add_argument('--out', default='pseudo_train'); ap.add_argument('--nproc', type=int, default=12)
    a = ap.parse_args()
    bp.SEED = SEED                      # render_seq reads the module global (inherited by forked workers)
    out = HERE / a.out; out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(bp.ROOT / 'data' / 'train.jsonl')]
    idx = {r['uid']: r for r in csv.DictReader(open(bp.REPO / 'DATA/noodles_final_20261026/splits/train_index.csv'))}
    rng = np.random.default_rng(SEED)
    chosen = bp.choose(rows, a.nseq, rng)
    jobs = []
    for si, (i, s, regime) in enumerate(chosen):
        r = rows[i]; ir = idx[r['uid']]
        assert [int(ir['width']), int(ir['height'])] == r['orig_size']
        jobs.append((si, r, str(bp.resolve_repo_path(ir['image_path'])), r['orig_size'][0], regime, a.T, 1.0, out, s))
    with Pool(a.nproc) as pool:
        res = pool.map(bp.render_seq, jobs, chunksize=1)
    with open(out / 'labels.jsonl', 'w') as f:
        for rr, _ in res:
            for x in rr:
                f.write(json.dumps(x, separators=(',', ':')) + '\n')
    json.dump(dict(seed=SEED, split='train', nseq=len(res), T=a.T, strength=1.0, regimes=bp.REGIMES,
                   sequences=[m for _, m in res]), open(out / 'sequences.json', 'w'), indent=1)
    print('wrote', len(res), 'sequences', sum(len(r) for r, _ in res), 'frames ->', out)


if __name__ == '__main__':
    main()
