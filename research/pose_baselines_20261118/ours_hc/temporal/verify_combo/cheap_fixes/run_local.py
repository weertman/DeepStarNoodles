#!/usr/bin/env python3
"""COPY of combo/run_local.py writing into verify_combo/cheap_fixes/results/NAME/.
Local copy of harness/run_postproc.py (copied from cand_ens_vote/run_local.py) that writes into combo/results/NAME/ instead of harness/results/
(same api.iter_units input, same process() contract, same dump_preds writer, then the unchanged harness evaluate.py).

python run_local.py --module cand.py[:process] --name NAME [--base h9] [--internals] [--kwargs '{...}'] [--nproc 8]
"""
import argparse, json, os, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
H = Path('$CAMPAIGN/ours_hc/temporal/harness')
sys.path.insert(0, str(H))
import run_postproc as RP  # noqa: E402  (its _load/_init/_run, unchanged)
from common import dump_preds  # noqa: E402
import api  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--module', required=True); ap.add_argument('--name', required=True)
    ap.add_argument('--base', default='h9'); ap.add_argument('--sets', default='pseudo,clips')
    ap.add_argument('--internals', action='store_true'); ap.add_argument('--nproc', type=int, default=8)
    ap.add_argument('--clips'); ap.add_argument('--kwargs', default='{}'); ap.add_argument('--no_eval', action='store_true')
    ap.add_argument('--ref', default='h9')
    a = ap.parse_args()
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    kw = json.loads(a.kwargs); sets = a.sets.split(',')
    out = HERE / 'results' / a.name; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); timing = {}
    clips = a.clips.split(',') if a.clips else None
    mod = str(Path(a.module.partition(':')[0]).resolve()) + (':' + a.module.partition(':')[2] if ':' in a.module else '')
    for kind in sets:
        units = list(api.iter_units(a.base, (kind,), a.internals, 'pseudo', clips))
        with Pool(a.nproc, initializer=RP._init, initargs=(mod, kw)) as pool:
            res = pool.map(RP._run, units, chunksize=1)
        if kind == 'pseudo':
            preds = {}
            for _, p, dt in res:
                preds.update(p)
            dump_preds(preds, out / 'preds_pseudo.json')
            timing['pseudo_s'] = sum(r[2] for r in res); timing['pseudo_frames'] = len(preds)
        else:
            for name, p, dt in res:
                dump_preds(p, out / 'preds_clips' / f'{name}.json'); timing[f'{name}_s'] = dt; timing[f'{name}_frames'] = len(p)
    json.dump(dict(vars(a), timing=timing, wall_s=round(time.time() - t0, 1)), open(out / 'run.json', 'w'), indent=1)
    if not a.no_eval:
        cmd = [sys.executable, str(H / 'evaluate.py'), '--method', a.name, '--ref', a.ref, '--out', str(out / 'metrics.json')]
        if 'pseudo' in sets:
            cmd += ['--preds_pseudo', str(out / 'preds_pseudo.json')]
        if 'clips' in sets:
            cmd += ['--preds_clips', str(out / 'preds_clips')] + (['--clips', a.clips] if a.clips else [])
        r = subprocess.run(cmd, check=True, capture_output=True, text=True)
        open(out / 'summary.txt', 'w').write(r.stdout)
        print(r.stdout.strip().splitlines()[-1])


if __name__ == '__main__':
    main()
