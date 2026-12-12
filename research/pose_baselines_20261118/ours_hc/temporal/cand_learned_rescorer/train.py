#!/usr/bin/env python3
"""Train the learned temporal rescorer (the ONLY place ground truth is read).

python train.py --route A|B --fset sf|sf_d4|causal|offline|causal_nod4|offline_nod4 [--theta_rule f1_8_s.t._f1_4]

Labels per candidate (train.py only, from labels.jsonl): y8 = matched in a greedy one-to-one assignment ordered by H9
score with Chamfer (pred resampled every 2 px, as the paper matcher) <= 8 px; y4 the same at 4 px.
Model: sklearn HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter<=300), early stopping on a
10% split_group_id-grouped holdout (log loss checked every 10 iterations, patience 3 checks, then refit on the 90%
at the best iteration).
Decision: keep p >= theta, then symmetric NMS at 5 px ordered by p. theta maximises pooled F1@8 subject to F1@4 >=
raw H9's F1@4 on the training data, using grouped 3-fold out-of-fold p on the training data (so theta is not picked on
in-sample, over-fitted p).
Route A: train on the TRAIN-crop pseudo-video (pseudo_train/, seed 20261127, 200 x 16) -> one model for val pseudo
and clips. Route B: 2-fold cross-fitting on the val pseudo-video by split_group_id (fold models for out-of-fold
pseudo predictions) + one model on all val pseudo for the clips (theta from the 2-fold OOF p).
Writes models/<route>_<fset>.pkl and models/<route>_<fset>.json (theta, iterations, importances, calibration, OOF
pseudo metrics).
"""
import argparse, json, os, pickle, sys, time
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
import numpy as np

os.environ.setdefault('OMP_NUM_THREADS', '4')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as FE  # noqa: E402
from common import H  # noqa: E402
sys.path.insert(0, '$DSN_REPO/CORE')
from deepstarnoodles.evaluate_decode import chamfer, _resample_polyline  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import log_loss, roc_auc_score  # noqa: E402

SEED = 20261127
LABELS = {'pseudo': H / 'pseudo' / 'labels.jsonl', 'pseudo_train': HERE / 'pseudo_train' / 'labels.jsonl'}
THETAS = np.round(np.arange(0.06, 0.90, 0.01), 3)


# ------------------------------------------------------------------ data + labels
def _gt_unit(args):
    frames, gts = args
    out = []
    for f, gt in zip(frames, gts):
        gt = [np.asarray(g, np.float64) for g in gt]
        C = np.full((len(f['s']), len(gt)), 1e9)
        for i, c in enumerate(f['c100']):
            dd = _resample_polyline(c.astype(np.float64), spacing=2.0)
            for j, g in enumerate(gt):
                C[i, j] = chamfer(dd, g)
        y = {}
        for tol in (8.0, 4.0):
            used = set(); lab = np.zeros(len(f['s']), bool)
            for i in range(len(f['s'])):                     # score-descending order
                cand = [(C[i, j], j) for j in range(len(gt)) if j not in used and C[i, j] <= tol]
                if cand:
                    used.add(min(cand)[1]); lab[i] = True
            y[tol] = lab
        pairs = sorted((C[i, j], i, j) for i in range(C.shape[0]) for j in range(C.shape[1]) if C[i, j] <= 8.0)
        out.append(dict(y8=y[8.0], y4=y[4.0], pairs=pairs, ngt=len(gt)))
    return out


@lru_cache(None)
def load_set(name):
    """-> dict(units, cols, frames (flat list), seq_group)."""
    D = pickle.load(open(HERE / 'feats' / f'{name}.pkl', 'rb'))
    gpath = HERE / 'feats' / f'{name}_gt.pkl'
    rows = {}; grp = {}
    for l in open(LABELS[name]):
        r = json.loads(l); rows[r['uid']] = r['arms_gt']; grp[r['seq']] = r['split_group_id']
    if gpath.exists():
        G = pickle.load(open(gpath, 'rb'))
    else:
        jobs = [(u['frames'], [rows[f['uid']] for f in u['frames']]) for u in D['units']]
        with Pool(16) as pool:
            G = pool.map(_gt_unit, jobs, chunksize=2)
        pickle.dump(G, open(gpath, 'wb'), protocol=4)
    for u, g in zip(D['units'], G):
        for f, gg in zip(u['frames'], g):
            f.update(gg); f['seq'] = u['name']; f['group'] = grp[u['name']]; f['regime_dt'] = u['ctx']['dt']
    D['frames'] = [f for u in D['units'] for f in u['frames']]
    return D


def table(frames, cols_all, fset):
    ci = [cols_all.index(c) for c in FE.cols_of(fset)]
    X = np.concatenate([f['X'][:, ci] for f in frames]) if frames else np.zeros((0, len(ci)))
    y8 = np.concatenate([f['y8'] for f in frames]); y4 = np.concatenate([f['y4'] for f in frames])
    g = np.concatenate([[f['group']] * len(f['s']) for f in frames])
    return X, y8, y4, g


# ------------------------------------------------------------------ decode + exact F1
def nms_by(p, dsym, keep0, r=FE.NMS_R):
    keep = keep0.copy()
    order = np.argsort(-np.where(keep0, p, -1.0), kind='stable')
    for a, i in enumerate(order):
        if not keep[i]:
            continue
        for j in order[a + 1:]:
            if keep[j] and dsym[i, j] <= r:
                keep[j] = False
    return keep


def decode(frames, P, theta, hyst=None):
    """P: list of per-frame p arrays. hyst=(theta_lo): keep p >= theta, or p >= theta_lo if linked (b1) to a candidate
    kept at t-1 (causal; frames must be in unit order). Returns list of keep masks."""
    out = []; prev = None; prev_uid_seq = None
    for f, p in zip(frames, P):
        k0 = p >= theta
        if hyst is not None and prev is not None and f.get('b1') is not None and f['t'] > 0 and f['seq'] == prev_uid_seq:
            b = f['b1']; ok = b >= 0
            lk = np.zeros(len(p), bool); lk[ok] = prev[b[ok]]
            k0 = k0 | ((p >= hyst) & lk)
        keep = nms_by(p, np.asarray(f['dsym'], np.float32), k0)
        out.append(keep); prev = keep; prev_uid_seq = f['seq']
    return out


def prf_frames(frames, keeps, tol):
    tp = fp = fn = 0
    for f, k in zip(frames, keeps):
        ud, ug = set(), set(); m = 0
        for c, i, j in f['pairs']:
            if c > tol or not k[i] or i in ud or j in ug:
                continue
            ud.add(i); ug.add(j); m += 1
        nk = int(k.sum()); tp += m; fp += nk - m; fn += f['ngt'] - m
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return dict(P=p, R=r, F1=2 * p * r / (p + r) if p + r else 0.0, tp=tp, fp=fp, fn=fn)


def h9_metrics(frames):
    keeps = [f['s'] >= FE.TAU_H9 for f in frames]
    return {t: prf_frames(frames, keeps, t) for t in (8.0, 4.0)}


def choose_theta(frames, P, hyst_delta=None):
    base = h9_metrics(frames); best = None; log = []
    for th in THETAS:
        ks = decode(frames, P, th, None if hyst_delta is None else th - hyst_delta)
        m8, m4 = prf_frames(frames, ks, 8.0), prf_frames(frames, ks, 4.0)
        log.append((float(th), m8['F1'], m4['F1'], m8['R']))
        if m4['F1'] >= base[4.0]['F1'] and (best is None or m8['F1'] > best[1]):
            best = (float(th), m8['F1'], m4['F1'])
    if best is None:                         # constraint infeasible: maximise F1@8 + F1@4
        th, a, b, _ = max(log, key=lambda x: x[1] + x[2]); best = (th, a, b)
    return best, base, log


# ------------------------------------------------------------------ model
def fit(X, y, g, seed=SEED):
    ug = np.unique(g); rng = np.random.default_rng(seed)
    hold = set(rng.choice(ug, max(1, int(round(0.1 * len(ug)))), replace=False))
    hm = np.array([x in hold for x in g])
    m = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=10, early_stopping=False,
                                       warm_start=True, random_state=seed)
    best, bi, bad = np.inf, 10, 0
    for it in range(10, 301, 10):
        m.set_params(max_iter=it); m.fit(X[~hm], y[~hm])
        ll = log_loss(y[hm], m.predict_proba(X[hm])[:, 1], labels=[0, 1])
        if ll < best - 1e-5:
            best, bi, bad = ll, it, 0
        else:
            bad += 1
            if bad >= 3:
                break
    m = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=bi, early_stopping=False, random_state=seed)
    m.fit(X[~hm], y[~hm])
    return m, dict(n_iter=bi, holdout_logloss=float(best), holdout_auc=float(roc_auc_score(y[hm], m.predict_proba(X[hm])[:, 1])))


def predict_frames(m, frames, cols_all, fset):
    ci = [cols_all.index(c) for c in FE.cols_of(fset)]
    n = [len(f['s']) for f in frames]
    if sum(n) == 0:
        return [np.zeros(0) for _ in frames]
    p = m.predict_proba(np.concatenate([f['X'][:, ci] for f in frames]).astype(np.float64))[:, 1]   # one batched call
    return np.split(p, np.cumsum(n)[:-1])


def group_folds(frames, k, seed=SEED):
    ug = sorted({f['group'] for f in frames}); rng = np.random.default_rng(seed)
    perm = list(rng.permutation(ug)); return {gg: i % k for i, gg in enumerate(perm)}


def oof(frames, cols_all, fset, k=3, seed=SEED):
    fold = group_folds(frames, k, seed); P = [None] * len(frames)
    for q in range(k):
        tr = [f for f in frames if fold[f['group']] != q]
        X, y8, _, g = table(tr, cols_all, fset)
        m, _ = fit(X, y8, g, seed)
        te = [i for i, f in enumerate(frames) if fold[f['group']] == q]
        for i, p in zip(te, predict_frames(m, [frames[i] for i in te], cols_all, fset)):
            P[i] = p
    return P


def importances(m, X, y, cols, seed=SEED):
    from sklearn.inspection import permutation_importance
    rng = np.random.default_rng(seed); sel = rng.choice(len(y), min(len(y), 20000), replace=False)
    r = permutation_importance(m, X[sel], y[sel], scoring='roc_auc', n_repeats=3, random_state=seed, n_jobs=1)
    return sorted([(c, float(v)) for c, v in zip(cols, r.importances_mean)], key=lambda x: -x[1])


def reliability(p, y, nb=10):
    b = np.minimum((p * nb).astype(int), nb - 1)
    return [dict(bin=f'{i / nb:.1f}-{(i + 1) / nb:.1f}', n=int((b == i).sum()), p_mean=float(p[b == i].mean()) if (b == i).any() else None,
                 frac_pos=float(y[b == i].mean()) if (b == i).any() else None) for i in range(nb)]


def train_full(frames, cols_all, fset, theta_frames=None, theta_P=None, hyst_delta=None):
    """Model on all `frames` + theta from OOF p on (theta_frames, theta_P) or a 3-fold OOF on `frames`."""
    X, y8, y4, g = table(frames, cols_all, fset)
    m, info = fit(X, y8, g)
    if theta_P is None:
        theta_frames, theta_P = frames, oof(frames, cols_all, fset)
    (th, f8, f4), base, log = choose_theta(theta_frames, theta_P, hyst_delta)
    po = np.concatenate(theta_P); yo = np.concatenate([f['y8'] for f in theta_frames])
    info.update(theta=th, theta_F1_8=f8, theta_F1_4=f4, theta_base=dict(F1_8=base[8.0]['F1'], F1_4=base[4.0]['F1']),
                theta_curve=log, oof_auc=float(roc_auc_score(yo, po)), oof_logloss=float(log_loss(yo, po)),
                reliability_oof=reliability(po, yo), n_rows=int(len(y8)), pos_rate=float(y8.mean()),
                importances=importances(m, X, y8, FE.cols_of(fset)))
    return m, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--route', required=True); ap.add_argument('--fset', required=True)
    ap.add_argument('--hyst_delta', type=float, default=None)
    a = ap.parse_args()
    t0 = time.time(); tag = f'{a.route}_{a.fset}' + (f'_hyst{a.hyst_delta:g}' if a.hyst_delta is not None else '')
    V = load_set('pseudo'); cols = V['cols']
    out = dict(route=a.route, fset=a.fset, cols=FE.cols_of(a.fset), cols_all=cols, hyst_delta=a.hyst_delta)
    if a.route == 'A':
        Tr = load_set('pseudo_train')
        m, info = train_full(Tr['frames'], cols, a.fset, hyst_delta=a.hyst_delta)
        out.update(kind='single', model=m, theta=info['theta'], info=info)
        Pv = predict_frames(m, V['frames'], cols, a.fset)
    else:
        fold = group_folds(V['frames'], 2)
        out['seq_fold'] = {f['seq']: fold[f['group']] for f in V['frames']}
        fm, finfo = [], []
        Pv = [None] * len(V['frames'])
        for q in (0, 1):
            tr = [f for f in V['frames'] if fold[f['group']] != q]
            m, info = train_full(tr, cols, a.fset, hyst_delta=a.hyst_delta)
            fm.append((m, info['theta'])); finfo.append(info)
            te = [i for i, f in enumerate(V['frames']) if fold[f['group']] == q]
            for i, p in zip(te, predict_frames(m, [V['frames'][i] for i in te], cols, a.fset)):
                Pv[i] = p
        mall, iall = train_full(V['frames'], cols, a.fset, theta_frames=V['frames'], theta_P=Pv, hyst_delta=a.hyst_delta)
        out.update(kind='crossfit', fold_models=fm, model=mall, theta=iall['theta'], info=iall, fold_info=finfo)
    # val-pseudo readout of this model (OOF for route B) with the frozen theta(s) -- quick check, harness is authoritative
    if a.route == 'A':
        ks = decode(V['frames'], Pv, out['theta'], None if a.hyst_delta is None else out['theta'] - a.hyst_delta)
    else:
        ks = [None] * len(V['frames'])
        for q in (0, 1):
            idx = [i for i, f in enumerate(V['frames']) if out['seq_fold'][f['seq']] == q]
            th = out['fold_models'][q][1]
            kq = decode([V['frames'][i] for i in idx], [Pv[i] for i in idx], th, None if a.hyst_delta is None else th - a.hyst_delta)
            for i, k in zip(idx, kq):
                ks[i] = k
    yv = np.concatenate([f['y8'] for f in V['frames']]); pv = np.concatenate(Pv)
    out['val_pseudo_quick'] = dict(F1_8=prf_frames(V['frames'], ks, 8.0), F1_4=prf_frames(V['frames'], ks, 4.0),
                                   h9=h9_metrics(V['frames']), auc=float(roc_auc_score(yv, pv)),
                                   auc_h9score=float(roc_auc_score(yv, np.concatenate([f['s'] for f in V['frames']]))),
                                   reliability=reliability(pv, yv))
    (HERE / 'models').mkdir(exist_ok=True)
    pickle.dump(out, open(HERE / 'models' / f'{tag}.pkl', 'wb'))
    js = {k: v for k, v in out.items() if k not in ('model', 'fold_models')}
    json.dump(js, open(HERE / 'models' / f'{tag}.json', 'w'), indent=1, default=float)
    q = out['val_pseudo_quick']
    print(f"{tag}: theta {out['theta']:.2f} iters {out['info']['n_iter']} | val-pseudo F1@8 {q['F1_8']['F1']:.4f} (h9 {q['h9'][8.0]['F1']:.4f}) "
          f"F1@4 {q['F1_4']['F1']:.4f} (h9 {q['h9'][4.0]['F1']:.4f}) R@8 {q['F1_8']['R']:.4f} (h9 {q['h9'][8.0]['R']:.4f}) "
          f"AUC {q['auc']:.4f} (h9 score {q['auc_h9score']:.4f}) | {time.time() - t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
