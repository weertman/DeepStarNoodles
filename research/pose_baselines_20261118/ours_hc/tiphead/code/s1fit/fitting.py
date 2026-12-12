"""Refit the stage-1 learned parts from one tracer's train1000 outputs (logic copied unchanged from the lenses).

Sources (copies in ref/):
  rescore arm model  = lenses/rescore/fit.py   `wide_fast none gb --nms ov0.55,id99 --lr 0.03 --iters 300 --leaf 8
                       --ltol2 4 --uniq 0 --drop p0_invalid,p0_continue,p0_base,cont_mean,cont_min,lost_max`  (J_ablate_gru
                       == final_arm.pkl): two HistGB classifiers on all WIDE candidates of train1000, non-unique labels
                       "min scorer chamfer to any GT <= 8 px" and "<= 4 px"; score = mean of the two.
  rescore pair model = lenses/rescore/fit_pair.py `wide_fast J_ablate_gru` (== final_pair.pkl): HistGB on candidate
                       pairs (chamfer < 25 or overlap > 0.2) whose arms are both within 12 px of a GT, label = same
                       nearest GT.
  EndFix             = lenses/bases/fit_basefix.py {base,tip} + fit_endfix.py (== endfix_models.pkl): rows = 8-px
                       greedy matches (paper matcher) of the PLAIN (published-param) trace of train1000; targets = GT end
                       minus predicted end in the end's local frame; four HistGB regressors (squared loss), targets
                       clipped at +-20 px.
Inputs are per-crop records built by eval_tracer.py; nothing here reads val.
"""
import copy
import numpy as np
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from . import feats, rescore

GRU_COLS = ["p0_invalid", "p0_continue", "p0_base", "cont_mean", "cont_min", "lost_max"]
ARM_HP = dict(learning_rate=0.03, max_iter=300, max_leaf_nodes=8, min_samples_leaf=40, l2_regularization=1.0, random_state=0)
PAIR_HP = dict(learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=40, random_state=0)
ENDFIX_HP = dict(loss="squared_error", learning_rate=0.05, max_iter=200, min_samples_leaf=50, l2_regularization=1.0, random_state=0)
ENDFIX_CLIP = 20.0


def _fit1(model, X, y):
    """One single-threaded fit. Multi-threaded OpenMP HistGB on a loaded shared box was 50-100x slower
    (spin-waiting threads); single-threaded fits run in parallel processes instead. Same models (deterministic)."""
    with threadpool_limits(1):
        return model.fit(X, y)


def fit_all(jobs, n_jobs=7):
    return Parallel(n_jobs=min(n_jobs, len(jobs)), backend="loky")(delayed(_fit1)(m, X, y) for m, X, y in jobs)


def _nnz(X):
    return np.nan_to_num(X, nan=0, posinf=99, neginf=-99)


def fit_rescore(crops, ltol=8.0, ltol2=4.0, w2=0.5):
    """crops: list of dict(X=(n,F) fast features, P=pair dict, C=(n,ngt) scorer cost, ngt, arms).
    Returns (arm_model, pair_model, info) in the layout of final_arm.pkl / final_pair.pkl."""
    names = feats.FAST_NAMES
    cols = [i for i, n in enumerate(names) if n not in GRU_COLS]
    X = _nnz(np.concatenate([c["X"][:, cols] for c in crops]))
    mc = np.concatenate([c["C"].min(1) if c["ngt"] else np.full(len(c["X"]), 99.) for c in crops])
    Xs, Ys = [], []
    for c in crops:
        if len(c["arms"]) < 2 or not c["ngt"]: continue
        ij, F = rescore.pair_features(c["arms"], c["P"])
        if not len(ij): continue
        g = c["C"].argmin(1); m = c["C"].min(1)
        ok = (m[ij[:, 0]] <= 12) & (m[ij[:, 1]] <= 12)
        Xs.append(F[ok]); Ys.append((g[ij[ok, 0]] == g[ij[ok, 1]]).astype(int))
    Xp, Yp = np.concatenate(Xs), np.concatenate(Ys)
    clf, clf2, pc = fit_all([(HistGradientBoostingClassifier(**ARM_HP), X, (mc <= ltol).astype(int)),
                             (HistGradientBoostingClassifier(**ARM_HP), X, (mc <= ltol2).astype(int)),
                             (HistGradientBoostingClassifier(**PAIR_HP), Xp, Yp)])
    arm = dict(clf=clf, clf2=clf2, w2=w2, cols=[names[i] for i in cols])
    pair = dict(pair_clf=pc, names=rescore.PAIR_NAMES)
    info = dict(n_arms=int(len(X)), pos8=float((mc <= ltol).mean()), pos4=float((mc <= ltol2).mean()),
                n_pairs=int(len(Yp)), dup_rate=float(Yp.mean()))
    return arm, pair, info


def endfix_targets(polys, gts, matches, frames_by_end):
    """Rows of fit_basefix.build for one crop: per 8-px match (i, j) and end, target (s, n) = (g0 - d0).(t, n)."""
    out = {e: [] for e in frames_by_end}
    for i, j, _ in matches:
        for e in frames_by_end:
            d = polys[i] if e == "base" else polys[i][::-1]
            g = gts[j] if e == "base" else gts[j][::-1]
            t, n = frames_by_end[e][i]
            v = np.asarray(g[0], float) - np.asarray(d[0], float)
            out[e].append((i, float(np.dot(v, t)), float(np.dot(v, n))))
    return out


def fit_endfix(rows):
    """rows: {end: (X (N,F), Y (N,2))} from train1000. Returns {(end, k): regressor} like endfix_models.pkl."""
    keys = [(e, k) for e in ("base", "tip") for k in (0, 1)]
    fits = fit_all([(HistGradientBoostingRegressor(**ENDFIX_HP), rows[e][0], np.clip(rows[e][1][:, k], -ENDFIX_CLIP, ENDFIX_CLIP))
                    for e, k in keys])
    return dict(zip(keys, fits))
