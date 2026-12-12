"""Verifier-only (reads pseudo GT). For cand_smooth_gap:
 1. regenerate predictions from cand.py with NO prep cache (no writes to the candidate folder) and diff vs saved preds;
 2. lag / over-smoothing on the pseudo move regime at temporal strides 1, 2, 3 (motion per step x1, x2, x3):
    F1@8/@4 per stride, tip error binned by GT tip motion per step, and closer-to-previous-GT fraction;
 3. arm-count check: per-frame count method - H9 (does it ever drop an arm?).
usage: verify_lag.py [nproc]"""
import json, sys, os, hashlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '1')
T = Path('$CAMPAIGN/ours_hc/temporal')
sys.path.insert(0, str(T / 'harness')); sys.path.insert(0, str(T / 'cand_smooth_gap'))
import api, cand  # noqa
from common import match_arms  # noqa
OUT = T / 'verify_smooth_gap'
CFGS = {
    'G2': {'mode': 'rts', 'xform': 'smooth_inc', 'lq_inc': 0, 'lq_base': 0, 'lq_L': 0, 'lq_theta': 0, 'gamma': 1, 'W': 3, 'G': 2},
    'W3': {'mode': 'rts', 'xform': 'smooth_inc', 'lq_inc': 0, 'lq_base': 0, 'lq_L': 0, 'lq_theta': 0, 'gamma': 1, 'W': 3, 'G': 0},
    'OE': {'mode': 'oneeuro', 'xform': 'filter_inc', 'lq_inc': 0, 'mincutoff': 0.6, 'beta': 0.0, 'dcutoff': 1.0, 'G': 0},
    'spec': {'mode': 'rts', 'xform': 'icp', 'lq_base': 0, 'lq_L': 0.5, 'lq_theta': 0, 'gamma': 0, 'W': 6, 'G': 0},
}
SAVED = {'G2': 'smooth_gap_rts_W3_G2', 'W3': 'smooth_rts_W3', 'OE': 'smooth_oneeuro_causal', 'spec': 'smooth_rts_specICP'}


def fold_of(g):
    return 'A' if int(hashlib.sha1(g.encode()).hexdigest()[:8], 16) % 2 == 0 else 'B'


def run(frames, ctx):
    P = cand.prep(frames, ctx, break_jump=True, K=8, use_cache=False)
    out = {'h9': [[np.asarray(p) for p in f['polys']] for f in frames]}
    for k, c in CFGS.items():
        o, _ = cand.smooth_unit(P, c)
        out[k] = [[np.asarray(a) for a in e['arms']] for e in o]
        out[k + '_filled'] = [e['filled'] for e in o]
    return out


def job(args):
    name, ctx, frames, stride = args
    fr = frames[::stride]
    c = dict(ctx, dt=ctx['dt'] * stride, name=f"{ctx['name']}_s{stride}")
    return name, stride, [f['uid'] for f in fr], run(fr, c)


def clip_job(args):
    name, ctx, frames = args
    return name, [f['uid'] for f in frames], run(frames, ctx)


def src(p, c):
    return np.asarray(p, float) * (c['side'] / 512.0) + np.array([c['left'], c['top']])


def tip_of(p, g):
    """endpoint of p matching GT tip g[-1]"""
    return p[-1] if np.linalg.norm(p[-1] - g[-1]) + np.linalg.norm(p[0] - g[0]) <= np.linalg.norm(p[0] - g[-1]) + np.linalg.norm(p[-1] - g[0]) else p[0]


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    lab = {}
    for l in open(T / 'harness' / 'pseudo' / 'labels.jsonl'):
        r = json.loads(l); lab[r['uid']] = r
    units = [u for u in api.iter_units('h9', ('pseudo',), internals=True)]
    move = [u for u in units if lab[u[2][0]['uid']]['regime'] == 'move']
    jobs = [(n, c, f, s) for n, c, f in move for s in (1, 2, 3)]
    with Pool(nproc) as pool:
        res = pool.map(job, jobs, chunksize=1)
        clips = [u for u in api.iter_units('h9', ('clips',), internals=True, clips=['flip_i2', 'sleepy_t04A'])]
        cres = pool.map(clip_job, clips, chunksize=1)
    import pickle
    pickle.dump({n: dict(uids=uids, **{k: v for k, v in o.items()}) for n, uids, o in cres}, open(OUT / 'clip_regen.pkl', 'wb'))
    pickle.dump(res, open(OUT / 'pseudo_move_regen.pkl', 'wb'))
    print('regen done', flush=True)
    return
    # 1. regeneration diff (stride 1 pseudo move + approved clips) vs saved preds
    diff = {}
    for k, d in SAVED.items():
        sp = json.load(open(T / 'cand_smooth_gap' / 'results' / d / 'preds_pseudo.json'))
        cnt_mis, maxd = 0, 0.0
        for n, s, uids, o in res:
            if s != 1:
                continue
            for u, A in zip(uids, o[k]):
                B = [np.asarray(a) for a in (sp[u]['arms'] if isinstance(sp[u], dict) else sp[u])]
                if len(A) != len(B):
                    cnt_mis += 1; continue
                for a, b in zip(A, B):
                    if len(a) == len(b):
                        maxd = max(maxd, float(np.abs(a - b).max()))
        cl = {}
        for n, uids, o in cres:
            sc = json.load(open(T / 'cand_smooth_gap' / 'results' / d / 'preds_clips' / f'{n}.json'))
            m = sum(len(A) != len((sc[u]['arms'] if isinstance(sc[u], dict) else sc[u])) for u, A in zip(uids, o[k]))
            cl[n] = m
        diff[k] = dict(pseudo_move_count_mismatch=cnt_mis, pseudo_move_maxabs=round(maxd, 3), clip_count_mismatch=cl)
    # 2. lag
    bins = [0, 2, 4, 8, 16, 1e9]
    S = {}
    for meth in ['h9'] + list(CFGS):
        for stride in (1, 2, 3):
            for fold in ('all', 'B'):
                tp = {8: 0, 4: 0}; fp = {8: 0, 4: 0}; fn = {8: 0, 4: 0}
                err = defaultdict(list); closer_prev = []; closer_next = []; sgn = []
                for n, s, uids, o in res:
                    if s != stride:
                        continue
                    rows = [lab[u] for u in uids]
                    if fold == 'B' and fold_of(rows[0]['split_group_id']) != 'B':
                        continue
                    for i, r in enumerate(rows):
                        dec = [np.asarray(a, np.float32) for a in o[meth][i]]
                        gt = [np.asarray(g, np.float32) for g in r['arms_gt']]
                        for tol in (8, 4):
                            m = match_arms(dec, gt, float(tol))
                            tp[tol] += m['tp']; fp[tol] += m['fp']; fn[tol] += m['fn']
                        if i == 0 or i == len(rows) - 1:
                            continue
                        m = match_arms(dec, gt, 8.0)
                        for pi, gi, c in m['matches']:
                            g0 = src(gt[gi], r['crop']); gp = src(rows[i - 1]['arms_gt'][gi], rows[i - 1]['crop'])
                            gn = src(rows[i + 1]['arms_gt'][gi], rows[i + 1]['crop'])
                            p = src(dec[pi], r['crop'])
                            tp_ = tip_of(p, g0)
                            mv = 0.5 * (np.linalg.norm(g0[-1] - gp[-1]) + np.linalg.norm(gn[-1] - g0[-1]))
                            e = np.linalg.norm(tp_ - g0[-1])
                            b = int(np.searchsorted(bins, mv, side='right') - 1)
                            err[b].append(e)
                            if mv > 4:
                                closer_prev.append(np.linalg.norm(tp_ - gp[-1]) < e)
                                closer_next.append(np.linalg.norm(tp_ - gn[-1]) < e)
                                v = gn[-1] - gp[-1]; v = v / (np.linalg.norm(v) + 1e-9)
                                sgn.append(float((tp_ - g0[-1]) @ v))   # <0: behind true motion (lag)
                f1 = {tol: 2 * tp[tol] / (2 * tp[tol] + fp[tol] + fn[tol]) for tol in (8, 4)}
                S[f'{meth}|s{stride}|{fold}'] = dict(
                    F1_8=round(f1[8], 4), F1_4=round(f1[4], 4),
                    tip_err_by_motion={f'{bins[b]}-{bins[b+1]}': [len(v), round(float(np.mean(v)), 3)] for b, v in sorted(err.items())},
                    closer_prev=round(float(np.mean(closer_prev)), 3) if closer_prev else None,
                    closer_next=round(float(np.mean(closer_next)), 3) if closer_next else None,
                    signed_along_motion=round(float(np.mean(sgn)), 3) if sgn else None, n_mv4=len(sgn))
    # 3. count check on approved clips + pseudo stride 1
    cnt = {}
    for k in CFGS:
        dd = []
        for n, uids, o in cres:
            d = np.array([len(a) - len(b) for a, b in zip(o[k], o['h9'])])
            cnt[f'{k}|{n}'] = dict(min=int(d.min()), max=int(d.max()), mean=round(float(d.mean()), 3),
                                   n_filled=int(sum(sum(f) for f in o[k + '_filled'])))
    json.dump(dict(regen=diff, lag=S, count=cnt), open(OUT / 'verify_lag.json', 'w'), indent=1)
    # save clip outputs for rendering
    import pickle
    pickle.dump({n: dict(uids=uids, **{k: v for k, v in o.items()}) for n, uids, o in cres}, open(OUT / 'clip_regen.pkl', 'wb'))
    print(json.dumps(diff))
    for k, v in S.items():
        print(k, v['F1_8'], v['F1_4'], v['closer_prev'], v['closer_next'], v['signed_along_motion'], v['tip_err_by_motion'])
    print(json.dumps(cnt))


if __name__ == '__main__':
    main()
