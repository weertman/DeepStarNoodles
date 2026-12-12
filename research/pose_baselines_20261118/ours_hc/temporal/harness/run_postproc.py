#!/usr/bin/env python3
"""Run any temporal post-processor on cached per-frame outputs (pseudo-video + clips), then evaluate it.

python run_postproc.py --module path/to/cand.py[:process] --name NAME [--base h9] [--sets pseudo,clips]
                       [--internals] [--nproc 8] [--clips a,b] [--kwargs '{"alpha": 0.5}'] [--no_eval]

The module defines   process(frames, ctx, **kwargs) -> list over frames of (list of (n,2) polylines in that frame's
crop px) or of {'arms': [...], 'ids': [...]}  (see api.py for frames / ctx). It is called once per unit (each of the
160 pseudo sequences independently, each clip whole), causally or not as the method chooses (report which).
Units run in a process pool (--nproc 1 for GPU post-processors). Outputs: results/NAME/preds_pseudo.json,
results/NAME/preds_clips/<clip>.json, results/NAME/metrics.json (+ summary line), results/NAME/run.json (args, time).
"""
import argparse, importlib.util, json, os, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import dump_preds  # noqa: E402
import api  # noqa: E402

_FN = None


def _load(spec):
    path, _, fn = spec.partition(':')
    s = importlib.util.spec_from_file_location('candidate_postproc', path)
    m = importlib.util.module_from_spec(s); sys.modules['candidate_postproc'] = m; s.loader.exec_module(m)
    return getattr(m, fn or 'process')


def _init(spec, kw):
    global _FN, _KW
    _FN, _KW = _load(spec), kw


def _run(job):
    name, ctx, frames = job
    t0 = time.time()
    out = _FN(frames, ctx, **_KW)
    assert len(out) == len(frames), f'{name}: {len(out)} outputs for {len(frames)} frames'
    return name, {f['uid']: o for f, o in zip(frames, out)}, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--module', required=True); ap.add_argument('--name', required=True)
    ap.add_argument('--base', default='h9'); ap.add_argument('--sets', default='pseudo,clips')
    ap.add_argument('--internals', action='store_true'); ap.add_argument('--nproc', type=int, default=8)
    ap.add_argument('--clips'); ap.add_argument('--kwargs', default='{}'); ap.add_argument('--no_eval', action='store_true')
    ap.add_argument('--ref', default='h9'); ap.add_argument('--pseudo_dir', default='pseudo')
    a = ap.parse_args()
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    kw = json.loads(a.kwargs); sets = a.sets.split(',')
    out = HERE / 'results' / a.name; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); timing = {}
    clips = a.clips.split(',') if a.clips else None
    for kind in sets:
        units = list(api.iter_units(a.base, (kind,), a.internals, a.pseudo_dir, clips))
        if a.nproc > 1:
            with Pool(a.nproc, initializer=_init, initargs=(a.module, kw)) as pool:
                res = pool.map(_run, units, chunksize=1)
        else:
            _init(a.module, kw); res = [_run(u) for u in units]
        if kind == 'pseudo':
            preds = {}
            for _, p, dt in res:
                preds.update(p)
            dump_preds(preds, out / 'preds_pseudo.json')
            timing['pseudo_s'] = sum(r[2] for r in res); timing['pseudo_frames'] = len(preds)
        else:
            for name, p, dt in res:
                dump_preds(p, out / 'preds_clips' / f'{name}.json'); timing[f'{name}_s'] = dt
    json.dump(dict(vars(a), timing=timing, wall_s=round(time.time() - t0, 1)), open(out / 'run.json', 'w'), indent=1)
    if not a.no_eval:
        cmd = [sys.executable, str(HERE / 'evaluate.py'), '--method', a.name, '--ref', a.ref, '--pseudo_dir', a.pseudo_dir,
               '--out', str(out / 'metrics.json')]
        if 'pseudo' in sets:
            cmd += ['--preds_pseudo', str(out / 'preds_pseudo.json')]
        if 'clips' in sets:
            cmd += ['--preds_clips', str(out / 'preds_clips')] + (['--clips', a.clips] if a.clips else [])
        subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
