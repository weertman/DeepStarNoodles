#!/usr/bin/env python3
"""Re-run the combination (combo/combo.py, imported read-only) on all 6 clips and keep the internals the harness
writer drops: byte_hyst's per-arm proposal index / score / EMA, the smoother's track for every output arm, and the
pre-smoothing (byte) curve for every output arm. Writes runs/<clip>.pkl in this folder. No GT.
"""
import os, pickle, sys, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np

os.environ.setdefault('OMP_NUM_THREADS', '1')
T = Path('$CAMPAIGN/ours_hc/temporal')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(T / 'harness')); sys.path.insert(0, str(T / 'combo'))
import api  # noqa: E402
import combo  # noqa: E402
from common import available_clips  # noqa: E402

BYTE, SMOOTH = combo.BYTE, combo.SMOOTH


def run_unit(args):
    name, ctx, frames = args
    bo = BYTE.process(frames, ctx, **combo.BYTE_CFG)
    fr2 = []
    for f, o in zip(frames, bo):
        g = {k: v for k, v in f.items() if k not in combo.INT_KEYS}
        g['polys'] = [p for p in o['arms']]
        fr2.append(g)
    cfg = {**SMOOTH.DEFAULT, **combo.SMOOTH_CFG}
    P = SMOOTH.prep(fr2, ctx, break_jump=cfg['break_jump'], K=cfg['K'], use_cache=False)
    out, _ = SMOOTH.smooth_unit(P, cfg)
    tracks = SMOOTH.build_tracks(P, 0)
    tj = {}
    for tid, tr in enumerate(tracks):
        for t, j in tr:
            tj[(tid, t)] = j
    rec = dict(name=name, ctx=ctx, frames=[])
    for t, (f, b, o) in enumerate(zip(frames, bo, out)):
        js = [tj[(tid, t)] for tid in o['ids']]
        tlen = {}
        for tid in o['ids']:
            tr = tracks[tid]; ts = [x[0] for x in tr]
            tlen[tid] = (ts[0], ts[-1])
        rec['frames'].append(dict(
            uid=f['uid'], time_s=f['time_s'], crop=f['crop'], image=f['image'],
            h9=[np.asarray(p) for p in f['polys']],
            h9_k=list(np.flatnonzero(f['keep'])), score=f['score'].astype(np.float64),
            byte=[np.asarray(p) for p in b['arms']], byte_meta=b['_meta'], byte_ids=b['ids'],
            byte_oriented=[P['arms_crop'][t][j] for j in range(len(P['arms_crop'][t]))],
            combo=[np.asarray(p) for p in o['arms']], combo_ids=o['ids'], combo_j=js,
            combo_track_span=[tlen[i] for i in o['ids']], seg=int(P['seg'][t]),
            centreline=np.asarray(f['centreline'], np.float32), support=np.asarray(f['support'], np.float32)))
    rec['P_log'] = P['log']; rec['contig'] = P['contig']
    rec['Ts'] = P['Ts']; rec['sc'] = P['sc']
    return name, rec


def main():
    clips = available_clips()
    units = list(api.iter_units('h9', ('clips',), True, 'pseudo', clips))
    with Pool(6) as p:
        res = p.map(run_unit, units, chunksize=1)
    (HERE / 'runs').mkdir(exist_ok=True)
    for name, rec in res:
        # reproduction against the combo's published predictions
        ref = json.load(open(T / 'combo' / 'results' / 'combo_byte_smooth' / 'preds_clips' / f'{name}.json'))
        nmis, dmax = 0, 0.0
        for f in rec['frames']:
            r = ref[f['uid']]; ra = r['arms'] if isinstance(r, dict) else r
            if len(ra) != len(f['combo']):
                nmis += 1; continue
            for a, b in zip(ra, f['combo']):
                dmax = max(dmax, float(np.abs(np.asarray(a) - b).max()))
        print(name, len(rec['frames']), 'count mismatches', nmis, 'max |d| vs published', round(dmax, 3), rec['P_log'], flush=True)
        pickle.dump(rec, open(HERE / 'runs' / f'{name}.pkl', 'wb'))


if __name__ == '__main__':
    main()
