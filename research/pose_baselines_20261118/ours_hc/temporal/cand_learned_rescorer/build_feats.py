#!/usr/bin/env python3
"""Feature tables for training / offline tuning (the same features.py code that process() runs at evaluation).

python build_feats.py --set pseudo|pseudo_train|clips|val [--nproc 12]
-> feats/<set>.pkl : list of units, each {name, ctx, frames: [{uid, t, X (n, all cols), s, c100 (n,100,2) f32,
   dsym (n,n) f16 candidate symmetric NMS distance, b1}]}, cols = features.ALL.
Ground truth is attached separately by train.py (labels.jsonl); nothing here reads it.
"""
import argparse, json, os, pickle, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

os.environ.setdefault('OMP_NUM_THREADS', '1')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as FE  # noqa: E402
import api  # noqa: E402  (harness, on path via features)
from common import CACHE, load_arms  # noqa: E402

ALL = FE.cols_of('offline')


def own_pseudo_units(pdir_name='pseudo_train', base='h9'):
    """api.pseudo_units for a pseudo set in this folder (cache in ./cache)."""
    pdir = HERE / pdir_name
    rows = [json.loads(l) for l in open(pdir / 'labels.jsonl')]
    preds = json.load(open(HERE / 'cache' / base / f'{pdir_name}_preds.json'))
    ints = api._internals(HERE / 'cache' / base / f'{pdir_name}_internals.npz')
    seqs = {}
    for r in rows:
        seqs.setdefault(r['seq'], []).append(dict(uid=r['uid'], t=r['t'], time_s=r['time_s'], image=str(pdir / r['image']),
                                                  crop=r['crop'], _regime=r['regime']))
    for s in sorted(seqs):
        fr = sorted(seqs[s], key=lambda f: f['t'])
        dt = api.PSEUDO_DT[fr[0]['_regime']]
        for f in fr:
            f.pop('_regime')
        yield s, dict(kind='pseudo', name=s, dt=dt, base=base, n_frames=len(fr)), api._attach(fr, preds, ints, True)


def val_units():
    """The 478 labelled val crops as one 'unit' of independent frames (single-frame features only)."""
    rows = [json.loads(l) for l in open(api.H.parent.parent.parent / 'data' / 'val.jsonl')]
    preds = json.load(open(CACHE / 'h9' / 'val_preds.json'))
    ints = api._internals(CACHE / 'h9' / 'val_internals.npz')
    fr = [dict(uid=r['uid'], t=k, time_s=float(k) * 1000.0, image='', crop=dict(left=0, top=0, side=512)) for k, r in enumerate(rows)]
    return [('val', dict(kind='val', name='val', dt=1.0, base='h9', n_frames=len(fr)), api._attach(fr, preds, ints, True))]


def pack(F, frames):
    out = []
    for Fi, f in zip(F, frames):
        n = len(Fi['s'])
        X = np.stack([np.asarray(Fi['X'].get(c, np.full(n, np.nan)), np.float64) for c in ALL], 1) if n else np.zeros((0, len(ALL)))
        nm = np.asarray(f['nms_m'], np.float32)[np.ix_(Fi['idx'], Fi['idx'])]
        out.append(dict(uid=f['uid'], t=f['t'], X=X.astype(np.float32), s=Fi['s'], c100=Fi['c100'].astype(np.float32),
                        dsym=(0.5 * (nm + nm.T)).astype(np.float16), b1=Fi.get('b1')))
    return out


def job(u):
    name, ctx, frames = u
    t0 = time.time()
    if ctx['kind'] == 'val':
        dp = str(CACHE / 'd4' / 'val_internals.npz')
        F = [FE.frame_feats(f, FE.d4_frame(dp, f['uid'])) for f in frames]
    else:
        F = FE.unit_feats(frames, ctx)
    return dict(name=name, ctx=ctx, frames=pack(F, frames)), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True); ap.add_argument('--nproc', type=int, default=12)
    a = ap.parse_args()
    if a.set == 'pseudo':
        units = list(api.iter_units('h9', ('pseudo',), True))
    elif a.set == 'pseudo_train':
        units = list(own_pseudo_units())
    elif a.set == 'clips':
        units = list(api.iter_units('h9', ('clips',), True))
    elif a.set == 'val':
        units = val_units()
    t0 = time.time()
    with Pool(min(a.nproc, len(units))) as pool:
        res = pool.map(job, units, chunksize=1)
    (HERE / 'feats').mkdir(exist_ok=True)
    pickle.dump(dict(cols=ALL, units=[r for r, _ in res]), open(HERE / 'feats' / f'{a.set}.pkl', 'wb'), protocol=4)
    print(f'{a.set}: {len(res)} units, {sum(len(r["frames"]) for r, _ in res)} frames, '
          f'{np.mean([len(f["s"]) for r, _ in res for f in r["frames"]]):.1f} cand/frame, unit time sum {sum(d for _, d in res):.0f}s, wall {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
