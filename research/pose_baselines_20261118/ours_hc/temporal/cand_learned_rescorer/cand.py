"""Harness post-processor: learned temporal rescorer (no ground truth; reads only cached H9 + D4 outputs).

run_postproc.py --module cand.py --name NAME --base h9 --internals --kwargs '{"model": "models/A_causal.pkl"}'
kwargs: model (pickle from train.py, path relative to this folder), hyst_delta (optional override; default = the
model's own setting). Causal models use only frames <= t; 'offline' models also look at t+1..t+5.
"""
import os, pickle, sys
from functools import lru_cache
os.environ.setdefault('OMP_NUM_THREADS', '1')
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as FE  # noqa: E402
from train import decode  # noqa: E402   (decoding only; train.py's label code is never called here)


@lru_cache(4)
def _model(path):
    return pickle.load(open(HERE / path if not Path(path).is_absolute() else path, 'rb'))


def rescore(frames, ctx, M):
    F = FE.unit_feats(frames, ctx, with_d4='d4' in FE.SETS[M['fset']])   # D4 is read only when the model uses it
    if M['kind'] == 'crossfit' and ctx['kind'] == 'pseudo':
        m, theta = M['fold_models'][M['seq_fold'][ctx['name']]]
    else:
        m, theta = M['model'], M['theta']
    cs = FE.cols_of(M['fset'])
    Xs = [FE.matrix(Fi, M['fset']) for Fi in F]; n = [len(x) for x in Xs]
    P = np.split(m.predict_proba(np.concatenate(Xs))[:, 1], np.cumsum(n)[:-1]) if sum(n) else [np.zeros(0) for _ in Xs]
    nm = [np.asarray(f['nms_m'], np.float32)[np.ix_(Fi['idx'], Fi['idx'])] for f, Fi in zip(frames, F)]
    light = [dict(seq=ctx['name'], t=f['t'], b1=Fi.get('b1'), dsym=0.5 * (n + n.T), s=Fi['s']) for f, Fi, n in zip(frames, F, nm)]
    return F, P, light, theta, cs


def process(frames, ctx, model, hyst_delta='model'):
    M = _model(model)
    hd = M.get('hyst_delta') if hyst_delta == 'model' else hyst_delta
    F, P, light, theta, _ = rescore(frames, ctx, M)
    keeps = decode(light, P, theta, None if hd is None else theta - hd)
    return [[c for c, k in zip(Fi['c100'], kk) if k] for Fi, kk in zip(F, keeps)]
