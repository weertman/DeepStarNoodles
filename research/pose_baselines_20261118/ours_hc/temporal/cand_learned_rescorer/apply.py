#!/usr/bin/env python3
"""Fast tuning path: apply a trained rescorer to the precomputed feature tables (identical features to cand.py) and
score with the harness evaluate.py (outputs in results/<tag>/). The final configuration is re-run through
run_postproc.py + cand.py and must match this path.

python apply.py --model A_causal [--theta 0.3] [--hyst_delta 0.1] [--tag NAME] [--no_eval]
"""
import argparse, json, os, pickle, subprocess, sys
from pathlib import Path
os.environ['OMP_NUM_THREADS'] = '2'
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as FE  # noqa: E402
from train import decode  # noqa: E402
from common import H, dump_preds  # noqa: E402

PY = '$PY'


def batch_predict(m, Xs):
    n = [len(x) for x in Xs]
    if sum(n) == 0:
        return [np.zeros(0) for _ in Xs]
    p = m.predict_proba(np.concatenate(Xs).astype(np.float64))[:, 1]
    return np.split(p, np.cumsum(n)[:-1])


def run(M, units, pseudo, theta_over=None, hd='model'):
    hd = M.get('hyst_delta') if hd == 'model' else hd
    cols = M['cols_all']; ci = [cols.index(c) for c in M['cols']]
    preds = {}
    for u in units:
        if M['kind'] == 'crossfit' and pseudo:
            m, th = M['fold_models'][M['seq_fold'][u['name']]]
        else:
            m, th = M['model'], M['theta']
        if theta_over is not None:
            th = theta_over
        fr = [dict(f, seq=u['name']) for f in u['frames']]
        P = batch_predict(m, [f['X'][:, ci] for f in fr])
        ks = decode(fr, P, th, None if hd is None else th - hd)
        for f, k in zip(fr, ks):
            preds[f['uid']] = [c for c, kk in zip(f['c100'], k) if kk]
        if not pseudo:
            preds = {**preds}
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--theta', type=float); ap.add_argument('--tag')
    ap.add_argument('--hyst_delta', default='model'); ap.add_argument('--no_eval', action='store_true')
    a = ap.parse_args()
    hd = a.hyst_delta if a.hyst_delta == 'model' else (None if a.hyst_delta == 'none' else float(a.hyst_delta))
    M = pickle.load(open(HERE / 'models' / f'{a.model}.pkl', 'rb'))
    tag = a.tag or a.model + (f'_th{a.theta:g}' if a.theta is not None else '') + ('' if a.hyst_delta == 'model' else f'_hd{a.hyst_delta}')
    out = HERE / 'results' / tag; out.mkdir(parents=True, exist_ok=True)
    Pd = pickle.load(open(HERE / 'feats' / 'pseudo.pkl', 'rb'))
    dump_preds(run(M, Pd['units'], True, a.theta, hd), out / 'preds_pseudo.json'); del Pd
    Cd = pickle.load(open(HERE / 'feats' / 'clips.pkl', 'rb'))
    for u in Cd['units']:
        dump_preds(run(M, [u], False, a.theta, hd), out / 'preds_clips' / f"{u['name']}.json")
    if not a.no_eval:
        r = subprocess.run([PY, str(H / 'evaluate.py'), '--method', tag, '--preds_pseudo', str(out / 'preds_pseudo.json'),
                            '--preds_clips', str(out / 'preds_clips'), '--out', str(out / 'metrics.json')],
                           capture_output=True, text=True, cwd=str(H))
        print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-2000:])


if __name__ == '__main__':
    main()
