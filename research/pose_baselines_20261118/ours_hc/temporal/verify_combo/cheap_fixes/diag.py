#!/usr/bin/env python3
"""Lens diagnostics for the two cheap byte_hyst fixes inside the combination (reads pseudo GT for scoring only;
nothing is tuned on it). Writes only into this folder (diag.json, clip_diag.pkl).

For every config (byte_hyst overrides inside combo_fix.process):
 1 stride check: pseudo 'move' sequences at temporal stride 1/2/3 (dt scaled), combination output (smoother on),
   F1@8 / F1@4 / P@8 / R@8 for H9, the unchanged combination (base) and each variant; paired cluster bootstrap over
   split_group_id (2000 resamples, same seed as combo/stride_check.py).
 2 late returns (pseudo, stride 1, byte stage): GT arms that H9 re-acquires at t (hit at 8 px at t, not at t-1);
   fraction the method also hits at t. GT hits H9 has and the method lacks, and vice versa.
 3 ghosts (pseudo, all strides, byte stage): emitted arms whose own score s_t < 0.31 and their precision at 8 px;
   added arms (no H9 arm within 8 px) and their precision.
 4 clips (all 6 measured, none rendered here): low-score emitted arms (s_t < 0.31, < 0.20), stacked near-copies
   (emitted pairs with symmetric Chamfer <= 12 crop px where one member has s_t < 0.31), H9 kept arms with no
   emitted arm within 8 px ("suppressed") and their max score, and the two stretches the verifier flagged
   (flip_i2 359.0-359.5 s, sleepy_t04A 237-240 s).
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'; os.environ['OPENBLAS_NUM_THREADS'] = '1'; os.environ['MKL_NUM_THREADS'] = '1'
import json, pickle, sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
T = Path('$CAMPAIGN/ours_hc/temporal')
sys.path.insert(0, str(T / 'harness')); sys.path.insert(0, str(HERE))
import api  # noqa: E402
from common import match_arms, chamfer  # noqa: E402
import combo_fix as CF  # noqa: E402

CFGS = {'base': {}, 'lo20': {'tau_lo': 0.20}, 'emit31': {'emit_hi': 0.31}, 'lo20_emit31': {'tau_lo': 0.20, 'emit_hi': 0.31},
        'lo15_emit31': {'tau_lo': 0.15, 'emit_hi': 0.31}, 'lo25_emit31': {'tau_lo': 0.25, 'emit_hi': 0.31},
        'lo20_emit35': {'tau_lo': 0.20, 'emit_hi': 0.35},
        'emit40': {'emit_hi': 0.40}, 'lo20_emit40': {'tau_lo': 0.20, 'emit_hi': 0.40}}
LAB = {}
for l in open(T / 'harness' / 'pseudo' / 'labels.jsonl'):
    r = json.loads(l); LAB[r['uid']] = r


def byte_stage(fr, c, kw):
    o = CF.BYTE.process(fr, c, **{**CF.BYTE_CFG, **kw})
    return [[np.asarray(a) for a in e['arms']] for e in o], [[m['s'] for m in e['_meta']] for e in o]


def covered(A, B, tol=8.0):
    return [any(chamfer(a, b) <= tol for b in B) for a in A]


def pseudo_job(args):
    name, ctx, frames, stride = args
    fr = frames[::stride]
    c = dict(ctx, dt=ctx['dt'] * stride, name=f"{ctx['name']}_s{stride}")
    gts = [[np.asarray(g, np.float64) for g in LAB[f['uid']]['arms_gt']] for f in fr]
    h9 = [[np.asarray(p) for p in f['polys']] for f in fr]
    move = LAB[fr[0]['uid']]['regime'] == 'move'
    res = {'group': LAB[fr[0]['uid']]['split_group_id'], 'stride': stride, 'move': move, 'acc': {}, 'byte': {}}

    def acc(arms):
        a = np.zeros((2, 3))
        for dec, gt in zip(arms, gts):
            m8 = match_arms(dec, gt, 8.0); m4 = match_arms(dec, gt, 4.0)
            a[0] += [m8['tp'], m8['fp'], m8['fn']]; a[1] += [m4['tp'], m4['fp'], m4['fn']]
        return a
    if move:
        res['acc']['h9'] = acc(h9)
    dh = [{gi for _, gi, _ in match_arms(h, g, 8.0)['matches']} for h, g in zip(h9, gts)]
    for cn, kw in CFGS.items():
        if move:
            res['acc'][cn] = acc([[np.asarray(x) for x in o['arms']] for o in CF.process(fr, c, **kw)])
        B, S = byte_stage(fr, c, kw)
        C = Counter()
        db = []
        for i, (b, s, h, g) in enumerate(zip(B, S, h9, gts)):
            mb = {pi: gi for pi, gi, _ in match_arms(b, g, 8.0)['matches']}
            db.append(set(mb.values()))
            for pi, (st, cov) in enumerate(zip(s, covered(b, h))):
                C['emit'] += 1; C['emit_tp'] += int(pi in mb)
                if st < 0.31:
                    C['low'] += 1; C['low_tp'] += int(pi in mb)
                if st < 0.20:
                    C['vlow'] += 1; C['vlow_tp'] += int(pi in mb)
                if not cov:
                    C['added'] += 1; C['added_tp'] += int(pi in mb)
            C['gt_h9_not_m'] += len(dh[i] - db[i]); C['gt_m_not_h9'] += len(db[i] - dh[i]); C['gt'] += len(g)
        for i in range(1, len(fr)):
            for gi in dh[i] - dh[i - 1]:
                C['h9_reacq'] += 1; C['reacq_has'] += int(gi in db[i])
        res['byte'][cn] = dict(C)
    return name, res


def clip_job(args):
    name, ctx, frames = args
    h9 = [[np.asarray(p) for p in f['polys']] for f in frames]
    h9s = [[float(f['score'][k]) for k in np.flatnonzero(f['keep'])] for f in frames]
    times = [round(float(f['time_s']), 2) for f in frames]
    out = {}
    for cn, kw in CFGS.items():
        B, S = byte_stage(frames, ctx, kw)
        C = Counter(); per = []
        for t, (b, s, h, hs) in enumerate(zip(B, S, h9, h9s)):
            low = [st < 0.31 for st in s]
            stack = 0
            for i in range(len(b)):
                for j in range(i + 1, len(b)):
                    if (low[i] or low[j]) and chamfer(b[i], b[j]) <= 12.0:
                        stack += 1
            sup = [sc for sc, cv in zip(hs, covered(h, b)) if not cv]
            add = [st for st, cv in zip(s, covered(b, h)) if not cv]
            C['frames'] += 1; C['emit'] += len(b); C['h9'] += len(h)
            C['low'] += sum(low); C['vlow'] += sum(st < 0.20 for st in s); C['stack_pairs'] += stack
            C['frames_stack'] += int(stack > 0)
            C['sup'] += len(sup); C['sup_ge35'] += sum(x >= 0.35 for x in sup); C['frames_sup'] += int(len(sup) > 0)
            C['added'] += len(add); C['added_low'] += sum(x < 0.31 for x in add)
            per.append(dict(t=t, time=times[t], n=len(b), nh=len(h), s=[round(x, 3) for x in s], sup=[round(x, 3) for x in sup],
                            add=[round(x, 3) for x in add], stack=stack))
        C['sup_max'] = max([x for p in per for x in p['sup']] + [0])
        cnt = np.array([p['n'] for p in per])
        C['dn_abs_mean_byte'] = float(np.abs(np.diff(cnt)).mean())
        out[cn] = dict(summary=dict(C), per=per)
    return name, out


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    units = list(api.iter_units('h9', ('pseudo',), True, 'pseudo', None))
    jobs = [(n, c, f, 1) for n, c, f in units] + \
           [(n, c, f, s) for n, c, f in units if LAB[f[0]['uid']]['regime'] == 'move' for s in (2, 3)]
    clips = list(api.iter_units('h9', ('clips',), True, 'pseudo', None))
    with Pool(nproc) as pool:
        cres = pool.map(clip_job, clips, chunksize=1)
        res = pool.map(pseudo_job, jobs, chunksize=1)
    pickle.dump((cres, res), open(HERE / 'diag_raw.pkl', 'wb'))
    f1 = lambda a: 2 * a[0] / (2 * a[0] + a[1] + a[2])
    rng = np.random.default_rng(20261126); R = {'stride': {}, 'pseudo_byte': {}, 'clips': {}}
    for s in (1, 2, 3):
        Rs = [r for _, r in res if r['stride'] == s and r['move']]
        g = np.array([r['group'] for r in Rs]); ug = np.unique(g); gi = {k: np.where(g == k)[0] for k in ug}
        boots = [np.concatenate([gi[k] for k in rng.choice(ug, len(ug))]) for _ in range(2000)]
        for ti, tol in ((0, 8), (1, 4)):
            A = {m: np.array([r['acc'][m][ti] for r in Rs]) for m in ['h9'] + list(CFGS)}
            for m in A:
                tot = A[m].sum(0)
                R['stride'][f's{s}|F1@{tol}|{m}'] = round(float(f1(tot)), 4)
                if tol == 8:
                    R['stride'][f's{s}|P@8|{m}'] = round(float(tot[0] / (tot[0] + tot[1])), 4)
                    R['stride'][f's{s}|R@8|{m}'] = round(float(tot[0] / (tot[0] + tot[2])), 4)
            for m in CFGS:
                for ref in ('h9', 'base'):
                    if m == ref:
                        continue
                    d = [f1(A[m][bb].sum(0)) - f1(A[ref][bb].sum(0)) for bb in boots]
                    R['stride'][f's{s}|F1@{tol}|{m}-{ref}'] = [round(float(f1(A[m].sum(0)) - f1(A[ref].sum(0))), 4)] + \
                        [round(float(x), 4) for x in np.percentile(d, [2.5, 97.5])]
        R['stride'][f's{s}|n_seq'] = len(Rs)
    for s in (1, 2, 3):
        for cn in CFGS:
            C = Counter()
            for _, r in res:
                if r['stride'] == s and (s == 1 or r['move']):
                    C.update(r['byte'][cn])
            C = dict(C)
            C['reacq_frac'] = round(C.get('reacq_has', 0) / max(C.get('h9_reacq', 0), 1), 4)
            for k in ('emit', 'low', 'vlow', 'added'):
                C[f'{k}_prec8'] = round(C.get(f'{k}_tp', 0) / max(C.get(k, 0), 1), 4)
            R['pseudo_byte'][f's{s}|{cn}'] = C
    keep = {}
    for name, out in cres:
        for cn, v in out.items():
            R['clips'][f'{name}|{cn}'] = v['summary']
        keep[name] = out
        for cn, v in out.items():
            if name == 'flip_i2':
                R['clips'][f'{name}|{cn}']['t359'] = [(p['time'], p['n'], p['nh'], p['s'], p['stack']) for p in v['per']
                                                      if 358.9 <= p['time'] <= 360.1]
            if name == 'sleepy_t04A':
                R['clips'][f'{name}|{cn}']['t237'] = [(p['time'], p['n'], p['nh'], p['sup']) for p in v['per']
                                                      if 236.5 <= p['time'] <= 240.5]
    json.dump(R, open(HERE / 'diag.json', 'w'), indent=1, default=float)
    pickle.dump(keep, open(HERE / 'clip_diag.pkl', 'wb'))
    print('done')


if __name__ == '__main__':
    main()
