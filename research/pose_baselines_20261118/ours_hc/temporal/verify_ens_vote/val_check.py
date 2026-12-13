"""Independent val check: regenerate chosen / h9-geometry / identity preds from cache internals, compare identity to
harness cache/h9/val_preds.json (real predictor output), score @8/@4 with paper match_arms, group bootstrap."""
import json, sys
from pathlib import Path
import numpy as np
T = Path('$CAMPAIGN/ours_hc/temporal')
sys.path.insert(0, str(T / 'cand_ens_vote'))
import cand
from common import CACHE, match_arms
ROOT = Path('$CAMPAIGN')
OUT = T / 'verify_ens_vote' / 'val'
rows = [json.loads(l) for l in open(ROOT / 'data' / 'val.jsonl')]
z = np.load(CACHE / 'h9' / 'val_internals.npz')
uids = [str(u) for u in z['uid']]
frames = [dict(uid=u, ctrl=z['ctrl'][i], score=z['score'][i], nms_m=z['nms_m'][i]) for i, u in enumerate(uids)]
cand.attach_d4(frames, dict(kind='val', name='val'))
F = {f['uid']: f for f in frames}
cfgs = {'identity': dict(w=1.0, theta=0.0, m=8.0, geom='h9'),
        'chosen': dict(w=0.8, theta=-0.1, z_miss=-2.0, add_d4=False, m=8.0, geom='avg'),
        'chosen_h9geom': dict(w=0.8, theta=-0.1, z_miss=-2.0, add_d4=False, m=8.0, geom='h9'),
        'h9_theta_only': dict(w=1.0, theta=-0.1, m=8.0, geom='h9'),   # just lowering H9 tau, no D4 score
        'h9_avg_only': dict(w=1.0, theta=0.0, m=8.0, geom='avg'),      # H9 existence, averaged geometry only
        }
P = {k: {r['uid']: cand.process_frame(F[r['uid']], **c) for r in rows} for k, c in cfgs.items()}
P['cache_h9'] = {u: [np.asarray(a, float) for a in v] for u, v in json.load(open(CACHE / 'h9' / 'val_preds.json')).items()}
P['cache_d4'] = {u: [np.asarray(a, float) for a in v] for u, v in json.load(open(CACHE / 'd4' / 'val_preds.json')).items()}
json.dump({u: [np.round(x, 3).tolist() for x in v] for u, v in P['chosen'].items()}, open(OUT / 'val_preds_chosen_verify.json', 'w'))
# identity vs real predictor output
nd = sum(len(P['identity'][u]) != len(P['cache_h9'][u]) for u in P['identity'])
print('identity vs cache_h9 count mismatches:', nd, 'of', len(rows))
folds = json.load(open(T / 'cand_ens_vote' / 'folds.json'))
print('folds keys', list(folds)[:5])
def counts(pred, tol):
    out = []
    for r in rows:
        gt = [np.asarray(g, np.float32) for g in r['arms_gt']]
        dec = [np.asarray(d, np.float32).reshape(-1, 2) for d in pred[r['uid']]]
        m = match_arms(dec, gt, tol); out.append((m['tp'], m['fp'], m['fn']))
    return np.array(out, float)
def f1(c):
    tp, fp, fn = c.sum(0); return 2 * tp / (2 * tp + fp + fn)
g = np.array([r['split_group_id'] for r in rows]); ug = np.unique(g)
rng = np.random.default_rng(0); B = [rng.choice(ug, len(ug)) for _ in range(1000)]
idx = {u: np.flatnonzero(g == u) for u in ug}
res = {}
for tol in (8.0, 4.0):
    C = {k: counts(p, tol) for k, p in P.items()}
    for k in C:
        res[f'{k}@{int(tol)}'] = round(f1(C[k]), 4)
    for k in ('chosen', 'chosen_h9geom', 'h9_theta_only', 'h9_avg_only'):
        d = [f1(C[k][np.concatenate([idx[b] for b in bs])]) - f1(C['identity'][np.concatenate([idx[b] for b in bs])]) for bs in B]
        res[f'{k}-identity@{int(tol)}'] = [round(f1(C[k]) - f1(C['identity']), 4), [round(np.percentile(d, 2.5), 4), round(np.percentile(d, 97.5), 4)]]
res['arms_per_crop'] = {k: round(float(np.mean([len(p[r['uid']]) for r in rows])), 3) for k, p in P.items()}
res['gt_arms_per_crop'] = round(float(np.mean([len(r['arms_gt']) for r in rows])), 3)
json.dump(res, open(OUT / 'val_check.json', 'w'), indent=1)
for k, v in res.items(): print(k, v)
