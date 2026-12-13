#!/usr/bin/env python3
"""Independent rerun of combo.process from cached H9 outputs (api.iter_units, h9 + internals), written only here.
python -B rerun.py NAME [smooth_off]
"""
import importlib.util, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.dont_write_bytecode = True
os.environ['OMP_NUM_THREADS'] = '1'
T = Path('$CAMPAIGN/ours_hc/temporal')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(T / 'harness'))
import api  # noqa
from common import dump_preds  # noqa

spec = importlib.util.spec_from_file_location('combo_v', T / 'combo' / 'combo.py')
C = importlib.util.module_from_spec(spec); sys.modules['combo_v'] = C; spec.loader.exec_module(C)
KW = {}


def job(u):
    name, ctx, frames = u
    t0 = time.time()
    out = C.process(frames, ctx, **KW)
    return name, ctx['kind'], {f['uid']: o for f, o in zip(frames, out)}, time.time() - t0, len(frames)


if __name__ == '__main__':
    name = sys.argv[1]
    if len(sys.argv) > 2 and sys.argv[2] == 'smooth_off':
        KW['smooth_off'] = True
    od = HERE / 'runs' / name
    units = list(api.iter_units('h9', ('pseudo', 'clips'), True))
    with Pool(int(os.environ.get('NP', 20))) as p:
        res = p.map(job, units, chunksize=1)
    pp, timing = {}, {}
    for n, kind, pr, dt, nf in res:
        if kind == 'pseudo':
            pp.update(pr); timing['pseudo_s'] = timing.get('pseudo_s', 0) + dt; timing['pseudo_frames'] = timing.get('pseudo_frames', 0) + nf
        else:
            dump_preds(pr, od / 'preds_clips' / f'{n}.json'); timing[n + '_s'] = dt; timing[n + '_frames'] = nf
    dump_preds(pp, od / 'preds_pseudo.json')
    json.dump(timing, open(od / 'timing.json', 'w'), indent=1)
    print(name, timing)
