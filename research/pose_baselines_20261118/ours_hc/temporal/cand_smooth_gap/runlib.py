"""Batch driver for cand.py: cached prep of every unit, fast config runs, fold-A / fold-B pseudo scoring with the harness
evaluator's own functions (evaluate.eval_seq / pseudo_summary / pseudo_compare; read-only import), clip scoring with
evaluate.clip_units / clip_summary / clip_compare, and extra clip jitter metrics (dlen p90, tip acceleration)."""
import hashlib, json, os, pickle, sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
HARNESS = Path('$CAMPAIGN/ours_hc/temporal/harness')
sys.path.insert(0, str(HARNESS)); sys.path.insert(0, str(HERE))
os.environ.setdefault('OMP_NUM_THREADS', '1')
import api  # noqa: E402
import evaluate as E  # noqa: E402
from common import CACHE, available_clips, clip_frames, clip_cfg, load_arms, resample, block_boot, dump_preds  # noqa: E402
import cand  # noqa: E402

PREP_INDEX = HERE / 'cache' / 'prep_index.pkl'


def fold_of(group):
    return 'A' if int(hashlib.sha1(group.encode()).hexdigest()[:8], 16) % 2 == 0 else 'B'


def _prep_job(args):
    name, ctx, frames, bj = args
    P = cand.prep(frames, ctx, break_jump=bj)
    return (ctx['kind'], name), P['_path'], P['log']


def build_all(nproc=24, bj=True, base='h9'):
    units = list(api.iter_units(base, ('pseudo', 'clips'), internals=True))
    with Pool(nproc) as pool:
        res = pool.map(_prep_job, [(n, c, f, bj) for n, c, f in units], chunksize=1)
    idx = {k: p for k, p, _ in res}
    logs = {f'{k[0]}:{k[1]}': l for k, _, l in res}
    with open(HERE / 'cache' / f'prep_index_bj{int(bj)}.pkl', 'wb') as fh:
        pickle.dump(idx, fh)
    return idx, logs


_P = {}


def _load(path):
    if path not in _P:
        with open(path, 'rb') as fh:
            _P[path] = pickle.load(fh)
    return _P[path]


def _smooth_job(args):
    key, path, cfg = args
    P = _load(path)
    out, st = cand.smooth_unit(P, cfg)
    return key, {u: o for u, o in zip(P['uids'], out)}, st


def run_cfg(cfg, idx, pool, sets=('pseudo', 'clip'), clips=None, reverse_idx=None):
    jobs = [(k, p, cfg) for k, p in idx.items() if k[0] in sets and (k[0] != 'clip' or clips is None or k[1] in clips)]
    res = pool.map(_smooth_job, jobs, chunksize=1)
    pseudo, clip, stats = {}, {}, defaultdict(float)
    for (kind, name), preds, st in res:
        for k, v in st.items():
            stats[f'{kind}_{k}'] += v
        if kind == 'pseudo':
            pseudo.update(preds)
        else:
            clip[name] = preds
    return pseudo, clip, dict(stats)


# ------------------------------------------------------------------------------------------- pseudo scoring
_LABELS = None


def labels():
    global _LABELS
    if _LABELS is None:
        rows = [json.loads(l) for l in open(HARNESS / 'pseudo' / 'labels.jsonl')]
        seqs = defaultdict(list)
        for r in rows:
            seqs[r['seq']].append(r)
        _LABELS = {s: sorted(v, key=lambda r: r['t']) for s, v in seqs.items()}
    return _LABELS


def _strip(e):
    return {'arms': e['arms'], 'ids': e['ids']} if isinstance(e, dict) else e


def pseudo_eval(preds, pool, ref_U=None):
    L = labels(); names = sorted(L)
    jobs = [(L[s], [_strip(preds[r['uid']]) for r in L[s]]) for s in names]
    U = pool.map(E.eval_seq, jobs, chunksize=2)
    meta = [dict(seq=s, regime=L[s][0]['regime'], group=L[s][0]['split_group_id'], family=L[s][0]['source_family'],
                 stratum=L[s][0]['stratum'], fold=fold_of(L[s][0]['split_group_id'])) for s in names]
    return U, meta


def summarise(U, meta, R=None):
    out = {}
    for tag, sel in (('all', None), ('A', lambda m: m['fold'] == 'A'), ('B', lambda m: m['fold'] == 'B'),
                     ('rest', lambda m: m['regime'] == 'rest'), ('move', lambda m: m['regime'] == 'move'),
                     ('A_rest', lambda m: m['fold'] == 'A' and m['regime'] == 'rest'),
                     ('A_move', lambda m: m['fold'] == 'A' and m['regime'] == 'move')):
        s = E.pseudo_summary(U, meta, sel)
        out[tag] = {k: s[k] for k in ('F1@8', 'F1@4', 'P@8', 'R@8', 'P@4', 'R@4', 'count_absdiff', 'events_per100', 'det_flicker_per100',
                                      'dup_blink_per100', 'err_tip_jitter_mean', 'err_tip_jitter_median', 'err_tip_jitter_p90',
                                      'err_base_jitter_mean', 'res_tip_mean', 'res_dlen_mean', 'split_per100', 'merge_per100',
                                      'appear_per100', 'vanish_per100', 'jump_per100', 'idsw_linker_per100', 'idsw_own_per100',
                                      'track_len_mean', 'fp_per_frame')}
        if R is not None and sel is not None and tag in ('A', 'B'):
            ix = [k for k in range(len(U)) if sel(meta[k])]
            cmp = E.pseudo_compare([U[k] for k in ix], [R[k] for k in ix], [meta[k] for k in ix])
            out[f'{tag}_vs_h9'] = {k: cmp[k] for k in ('F1@8', 'F1@4', 'R@8', 'P@8', 'err_tip_jitter_mean', 'count_absdiff', 'events_per100')}
    return out


# ------------------------------------------------------------------------------------------- clip scoring
def clip_eval(preds, clip, pool, R=None):
    P = {u: _strip(v) for u, v in preds.items()}
    U = E.clip_units(P, clip, pool)
    d = E.clip_summary(U, clip)
    if R is not None:
        d['vs_ref'] = E.clip_compare(U, R, clip)
    return d, U


def ref_clip_units(clip, pool, base='h9'):
    return E.clip_units(json.load(open(CACHE / base / 'clips' / f'{clip}.json')), clip, pool)


def ref_pseudo(pool, base='h9'):
    return pseudo_eval(json.load(open(CACHE / base / 'pseudo_preds.json')), pool)


# ------------------------------------------------------------------------------------------- extra clip jitter metrics
def _orient(P):
    if not P:
        return P
    cen = np.mean([p.mean(0) for p in P], 0)
    return [p[::-1] if np.linalg.norm(p[-1] - cen) < np.linalg.norm(p[0] - cen) else p for p in P]


def _extra_trans(args):
    A, B, side = args
    L, R, t, cost = cand.link([resample(a, 2.0) for a in A], [resample(b, 2.0) for b in B], side / 512.0)
    M = cand.H(R, t)
    tips, bases, dl = [], [], []
    for i, j in L:
        a = cand.happly(M, A[i]); b = B[j]
        if np.linalg.norm(a[0] - b[-1]) + np.linalg.norm(a[-1] - b[0]) < np.linalg.norm(a[0] - b[0]) + np.linalg.norm(a[-1] - b[-1]):
            b = b[::-1]
        tips.append(float(np.linalg.norm(a[-1] - b[-1]))); bases.append(float(np.linalg.norm(a[0] - b[0])))
        dl.append(abs(cand.arc_length(A[i]) - cand.arc_length(B[j])))
    return dict(L=L, M=M, tip=tips, base=bases, dlen=dl)


def clip_extra(preds, clip, pool):
    """Per-transition residual tip/base/dlen lists and second-difference tip acceleration (src px) of linked triples."""
    fr = clip_frames(clip); cfg = clip_cfg(clip)
    times = np.array([f['time_s'] for f in fr])
    A = [_orient([cand.to_src(a, f['crop']) for a in load_arms(_strip(preds[f['uid']]))]) for f in fr]
    trans = [t for t in range(len(fr) - 1) if abs(times[t + 1] - times[t] - cfg['dt']) < 1e-6]
    recs = pool.map(_extra_trans, [(A[t], A[t + 1], fr[t]['crop']['side']) for t in trans], chunksize=4)
    rec = dict(zip(trans, recs))
    acc = defaultdict(list)       # per transition index t (middle frame t+1) -> accelerations
    for t in trans:
        if t + 1 not in rec:
            continue
        r0, r1 = rec[t], rec[t + 1]
        fwd = {i: j for i, j in r1['L']}
        Minv = np.linalg.inv(r1['M'])
        for i, j in r0['L']:
            if j not in fwd:
                continue
            k = fwd[j]
            pm = cand.happly(r0['M'], A[t][i]); p0 = A[t + 1][j]; pp = cand.happly(Minv, A[t + 2][k])
            tips = []
            for q in (pm, pp):
                tips.append(q[-1] if np.linalg.norm(q[-1] - p0[-1]) <= np.linalg.norm(q[0] - p0[-1]) else q[0])
            acc[t].append(float(np.linalg.norm(tips[1] - 2 * p0[-1] + tips[0])))
    return dict(trans=trans, tip=[rec[t]['tip'] for t in trans], base=[rec[t]['base'] for t in trans],
                dlen=[rec[t]['dlen'] for t in trans], acc=[acc.get(t, []) for t in trans], block=cfg['block'])


def extra_summary(X):
    cat = lambda k: np.concatenate([np.asarray(v, float) for v in X[k]] + [np.zeros(0)])
    tip, base, dl, acc = cat('tip'), cat('base'), cat('dlen'), cat('acc')
    q = lambda a, p: float(np.percentile(a, p)) if len(a) else None
    return dict(tip_median=q(tip, 50), tip_p90=q(tip, 90), base_median=q(base, 50), base_p90=q(base, 90),
                dlen_median=q(dl, 50), dlen_p90=q(dl, 90), acc_median=q(acc, 50), acc_p90=q(acc, 90), acc_mean=float(acc.mean()) if len(acc) else None)


def extra_compare(X, Y, nboot=2000, seed=20261126):
    """Block-bootstrap CIs (same transition blocks as the harness) for method - ref of tip median/p90, dlen p90, acc mean."""
    blk = np.array(X['trans']) // X['block']; ub = np.unique(blk)
    assert X['trans'] == Y['trans']
    rng = np.random.default_rng(seed)
    by = lambda Z, k: {b: np.concatenate([np.asarray(Z[k][i], float) for i in np.where(blk == b)[0]] + [np.zeros(0)]) for b in ub}
    stats = {'tip_median': ('tip', lambda a: np.median(a)), 'tip_p90': ('tip', lambda a: np.percentile(a, 90)),
             'dlen_p90': ('dlen', lambda a: np.percentile(a, 90)), 'acc_mean': ('acc', lambda a: a.mean()),
             'base_median': ('base', lambda a: np.median(a))}
    out = {}
    for name, (k, fn) in stats.items():
        bx, byy = by(X, k), by(Y, k)
        vx = fn(np.concatenate(list(bx.values()))); vy = fn(np.concatenate(list(byy.values())))
        d = []
        for _ in range(500 if nboot > 500 else nboot):
            s = rng.choice(ub, len(ub))
            ax = np.concatenate([bx[b] for b in s]); ay = np.concatenate([byy[b] for b in s])
            if len(ax) and len(ay):
                d.append(fn(ax) - fn(ay))
        ci = [float(x) for x in np.percentile(d, [2.5, 97.5])]
        out[name] = dict(method=float(vx), ref=float(vy), diff=float(vx - vy), rel=float((vx - vy) / vy) if vy else None, ci95=ci,
                         sig=bool(ci[0] > 0 or ci[1] < 0))
    return out
