#!/usr/bin/env python3
"""Single-frame check on the 478 REAL val crops: apply a single-frame-feature model (sf / sf_d4) to cached H9 val
internals and score with the paper scorer (harness/score.py) at 8 px, plus F1@4 with the same matcher.
python val_single.py --model A_sf [--theta T]
Route B (cross-fit on val pseudo) models are read out group-clean: a crop whose split_group_id is in fold q of the
cross-fit is scored with fold model q (trained only on the other fold's groups); a crop whose group never entered the
val pseudo-video is scored with the all-val-pseudo model (which never saw that group).
"""
import argparse, json, os, pickle, subprocess, sys
os.environ['OMP_NUM_THREADS'] = '2'
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from train import decode  # noqa: E402
from common import ROOT, dump_preds, match_arms  # noqa: E402
PY = '$PY'


def f1(preds, rows, tol):
    tp = fp = fn = 0
    for r in rows:
        m = match_arms([np.asarray(a, np.float32) for a in preds[r['uid']]], [np.asarray(g, np.float32) for g in r['arms_gt']], tol)
        tp += m['tp']; fp += m['fp']; fn += m['fn']
    p, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(P=p, R=rc, F1=2 * p * rc / max(p + rc, 1e-9))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--theta', type=float)
    a = ap.parse_args()
    M = pickle.load(open(HERE / 'models' / f'{a.model}.pkl', 'rb'))
    assert M['fset'] in ('sf', 'sf_d4'), 'single-frame models only'
    D = pickle.load(open(HERE / 'feats' / 'val.pkl', 'rb')); u = D['units'][0]
    ci = [M['cols_all'].index(c) for c in M['cols']]
    th = a.theta if a.theta is not None else M['theta']
    fr = [dict(f, seq=f['uid']) for f in u['frames']]          # independent frames (no hysteresis)
    rows = [json.loads(l) for l in open(ROOT / 'data' / 'val.jsonl')]
    if M['kind'] == 'crossfit':
        seq_src = {}
        for l in open(ROOT / 'ours_hc/temporal/harness/pseudo/labels.jsonl'):
            r = json.loads(l); seq_src[r['seq']] = r['split_group_id']
        gfold = {seq_src[s]: q for s, q in M['seq_fold'].items()}
        grp = {r['uid']: r['split_group_id'] for r in rows}
        ks = []
        for f in fr:
            q = gfold.get(grp[f['uid']])
            m, t = (M['model'], th) if q is None else M['fold_models'][q]
            p = m.predict_proba(f['X'][:, ci].astype(np.float64))[:, 1] if len(f['s']) else np.zeros(0)
            ks += decode([f], [p], t if a.theta is None else a.theta)
        print(f"route B group-clean readout: {sum(grp[f['uid']] in gfold for f in fr)} crops via fold models, rest via all-model")
    else:
        P = [M['model'].predict_proba(f['X'][:, ci].astype(np.float64))[:, 1] if len(f['s']) else np.zeros(0) for f in fr]
        ks = decode(fr, P, th)
    preds = {f['uid']: [c for c, k in zip(f['c100'], kk) if k] for f, kk in zip(fr, ks)}
    out = HERE / 'results' / (f'val_single_{a.model}' + ('' if a.theta is None else f'_th{th:g}'))
    out.mkdir(parents=True, exist_ok=True)
    dump_preds(preds, out / 'val_preds.json')
    h9 = json.load(open(ROOT / 'ours_hc/temporal/harness/cache/h9/val_preds.json'))
    res = {'model': a.model, 'theta': th, 'F1@8': f1(preds, rows, 8.0), 'F1@4': f1(preds, rows, 4.0),
           'h9_F1@8': f1(h9, rows, 8.0), 'h9_F1@4': f1(h9, rows, 4.0)}
    subprocess.run([PY, str(ROOT / 'harness' / 'score.py'), '--pred', str(out / 'val_preds.json'), '--out', str(out / 'score_py.json')],
                   check=True, capture_output=True)
    res['score_py'] = json.load(open(out / 'score_py.json'))
    json.dump(res, open(out / 'val_single.json', 'w'), indent=1, default=float)
    print(f"{a.model} theta {th:.2f}: val F1@8 {res['F1@8']['F1']:.4f} R {res['F1@8']['R']:.4f} F1@4 {res['F1@4']['F1']:.4f} | "
          f"H9 F1@8 {res['h9_F1@8']['F1']:.4f} R {res['h9_F1@8']['R']:.4f} F1@4 {res['h9_F1@4']['F1']:.4f}")


if __name__ == '__main__':
    main()
