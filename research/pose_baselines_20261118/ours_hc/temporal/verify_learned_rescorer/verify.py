#!/usr/bin/env python3
"""Adversarial checks of cand_learned_rescorer (verifier's own script; reads GT only for pseudo-video analysis).
A. geometry identity: every output arm is one of the frame's own H9 proposals (no smoothing / freezing).
B. pseudo-video: recall by frame index; H9-onset recovery (GT arm detected by H9 at t but not t-1: does the rescorer
   have it at t?); onset latency; arm-count bias; matched Chamfer error in the move regime (geometric lag).
C. clips: H9 tracks that start mid-run and last >= 10 frames ("appearing" arms): rescorer coverage delay.
python verify.py PRED_DIR
"""
import json, sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np
H = Path('$CAMPAIGN/ours_hc/temporal/harness')
sys.path.insert(0, str(H))
from common import match_arms, load_arms, resample, chamfer, transition, clip_frames, clip_cfg  # noqa
from evaluate import to_src  # noqa
import api  # noqa

PD = Path(sys.argv[1]); OUT = Path(__file__).resolve().parent
H9P = json.load(open(H / 'cache/h9/pseudo_preds.json')); RSP = json.load(open(PD / 'preds_pseudo.json'))
res = {}

# ---------------- A. geometry identity (clips + pseudo, first 40 seqs)
def ident(args):
    frames, preds = args
    bad = tot = 0; maxd = 0.0
    for f in frames:
        C = api.curves(f, 100)
        for a in load_arms(preds[f['uid']]):
            d = np.abs(C - a[None]).max(axis=(1, 2)).min(); tot += 1; maxd = max(maxd, d); bad += d > 0.02
    return bad, tot, maxd

jobs = []
for name, ctx, frames in api.iter_units('h9', ('pseudo',), True):
    if int(name[1:]) < 40:
        jobs.append((frames, RSP))
for name, ctx, frames in api.iter_units('h9', ('clips',), True, clips=['flip_i2', 'sleepy_t04A']):
    jobs.append((frames, json.load(open(PD / 'preds_clips' / f'{name}.json'))))
with Pool(8) as pool:
    r = pool.map(ident, jobs)
res['A_identity'] = dict(non_proposal_arms=int(sum(x[0] for x in r)), arms=int(sum(x[1] for x in r)), max_dev_px=float(max(x[2] for x in r)))
print('A', res['A_identity'], flush=True)

# ---------------- B. pseudo
rows = [json.loads(l) for l in open(H / 'pseudo/labels.jsonl')]
seqs = defaultdict(list)
for r in rows:
    seqs[r['seq']].append(r)

def seqjob(s):
    rr = sorted(seqs[s], key=lambda r: r['t'])
    out = []
    for r in rr:
        G = [np.asarray(g) for g in r['arms_gt']]
        d = {}
        for k, P in (('h9', H9P), ('rs', RSP)):
            A = load_arms(P[r['uid']]); m = match_arms(A, G, 8.0)
            det = np.zeros(len(G), bool); err = np.full(len(G), np.nan)
            for i, j, dd in m['matches']:
                det[j] = True; err[j] = dd
            d[k] = (det, err, len(A))
        out.append(dict(t=r['t'], regime=r['regime'], ngt=len(G), **d))
    return out

with Pool(16) as pool:
    S = pool.map(seqjob, sorted(seqs))
rec_t = defaultdict(lambda: [0, 0, 0])
on = dict(n=0, rs_at_t=0); on_reg = defaultdict(lambda: [0, 0]); off = dict(n=0, rs_kept=0)
lat = []; err = defaultdict(list); cnt = defaultdict(list)
for sq in S:
    for t, f in enumerate(sq):
        rec_t[t][0] += f['h9'][0].sum(); rec_t[t][1] += f['rs'][0].sum(); rec_t[t][2] += f['ngt']
        cnt['h9'].append(f['h9'][2] - f['ngt']); cnt['rs'].append(f['rs'][2] - f['ngt'])
        both = f['h9'][0] & f['rs'][0]
        if f['regime'] == 'move':
            err['h9'] += list(f['h9'][1][both]); err['rs'] += list(f['rs'][1][both])
        if t == 0:
            continue
        p = sq[t - 1]
        o = f['h9'][0] & ~p['h9'][0]
        on['n'] += o.sum(); on['rs_at_t'] += (o & f['rs'][0]).sum()
        on_reg[f['regime']][0] += o.sum(); on_reg[f['regime']][1] += (o & f['rs'][0]).sum()
        v = ~f['h9'][0] & p['h9'][0]
        off['n'] += v.sum(); off['rs_kept'] += (v & f['rs'][0]).sum()
        # latency for H9 onset runs lasting >= 3 frames
        for j in np.nonzero(o)[0]:
            if t + 2 < len(sq) and sq[t + 1]['h9'][0][j] and sq[t + 2]['h9'][0][j]:
                L = next((k for k in range(0, len(sq) - t) if sq[t + k]['rs'][0][j]), None)
                lat.append(-1 if L is None else L)
lat = np.array(lat)
res['B_pseudo'] = dict(
    recall_by_t={t: dict(h9=v[0] / v[2], rs=v[1] / v[2]) for t, v in sorted(rec_t.items()) if t in (0, 1, 2, 3, 5, 10, 20, 31)},
    h9_onset=dict(n=int(on['n']), rs_has_it_at_t=float(on['rs_at_t'] / on['n']),
                  by_regime={k: dict(n=int(a), frac=float(b / a)) for k, (a, b) in on_reg.items()}),
    h9_offset=dict(n=int(off['n']), rs_still_has=float(off['rs_kept'] / off['n'])),
    onset_runs_ge3=dict(n=int(len(lat)), lat0=float((lat == 0).mean()), lat1=float((lat == 1).mean()), lat2plus=float((lat >= 2).mean()),
                        never=float((lat == -1).mean())),
    count_bias=dict(h9=float(np.mean(cnt['h9'])), rs=float(np.mean(cnt['rs']))),
    move_matched_chamfer_both=dict(h9=float(np.nanmean(err['h9'])), rs=float(np.nanmean(err['rs'])), n=len(err['h9'])))
print('B', json.dumps(res['B_pseudo'], default=float), flush=True)

# ---------------- C. clips: appearing H9 tracks
def tracks(fr, preds):
    cfg = clip_cfg(fr[0]['clip']); T = len(fr)
    A = [load_arms(preds[f['uid']]) for f in fr]
    S = [[resample(to_src(a, f['crop']), 2.0) for a in x] for x, f in zip(A, fr)]
    tim = np.array([f['time_s'] for f in fr])
    cont = [abs(tim[t + 1] - tim[t] - cfg['dt']) < 1e-6 for t in range(T - 1)]
    ids = []; nxt = 0; start = {}; runstart = []
    rs = 0
    for t in range(T):
        if t > 0 and not cont[t - 1]:
            rs = t
        runstart.append(rs)
        cur = [-1] * len(S[t])
        if t > 0 and cont[t - 1]:
            rec = transition(S[t - 1], S[t], fr[t]['crop']['side'] / 512.0, 'icp')
            for i, j in rec['links']:
                cur[j] = ids[t - 1][i]
        for j in range(len(cur)):
            if cur[j] < 0:
                cur[j] = nxt; start[nxt] = t; nxt += 1
        ids.append(cur)
    return A, ids, start, runstart

def clipjob(c):
    fr = [dict(f, clip=c) for f in clip_frames(c)]
    h9 = json.load(open(H / 'cache/h9/clips' / f'{c}.json')); rs = json.load(open(PD / 'preds_clips' / f'{c}.json'))
    A, ids, start, runstart = tracks(fr, h9)
    R = [[resample(a, 2.0) for a in load_arms(rs[f['uid']])] for f in fr]
    occ = defaultdict(list)
    for t, x in enumerate(ids):
        for j, k in enumerate(x):
            occ[k].append((t, j))
    out = []
    for k, L in occ.items():
        t0 = L[0][0]
        if len(L) < 10 or t0 == runstart[t0]:
            continue
        cov = []
        for t, j in L:
            a = resample(A[t][j], 2.0)
            cov.append(bool(R[t]) and min(chamfer(a, b) for b in R[t]) <= 4.0)
        d = next((q for q, v in enumerate(cov) if v), None)
        out.append(dict(track=k, t0=t0, uid0=fr[t0]['uid'], len=len(L), delay=-1 if d is None else d, cover=float(np.mean(cov))))
    # overall coverage of H9 kept arms + rescorer-only arms
    hc = tot = ro = rtot = 0
    for t, f in enumerate(fr):
        Hs = [resample(a, 2.0) for a in A[t]]
        for a in Hs:
            tot += 1; hc += bool(R[t]) and min(chamfer(a, b) for b in R[t]) <= 4.0
        for b in R[t]:
            rtot += 1; ro += not (Hs and min(chamfer(a, b) for a in Hs) <= 4.0)
    return c, out, dict(h9_arms=tot, h9_covered=hc / max(tot, 1), rs_arms=rtot, rs_only=ro / max(rtot, 1))

with Pool(6) as pool:
    CC = pool.map(clipjob, ['flip_i2', 'sleepy_t04A', 'flip_i3_R1W1', 'flip_i9_R3W1', 'sleepy_t04B', 'sleepy_t06C'])
res['C_clips'] = {}
for c, out, ov in CC:
    d = np.array([o['delay'] for o in out]) if out else np.zeros(0)
    res['C_clips'][c] = dict(appearing_tracks=len(out), delay0=float((d == 0).mean()) if len(d) else None,
                             delay1_2=float(((d >= 1) & (d <= 2)).mean()) if len(d) else None,
                             delay3plus=float((d >= 3).mean()) if len(d) else None, never=float((d == -1).mean()) if len(d) else None,
                             mean_cover=float(np.mean([o['cover'] for o in out])) if out else None, **ov,
                             worst=sorted(out, key=lambda o: (o['delay'] == -1, o['delay'], -o['len']), reverse=True)[:6])
    print('C', c, {k: v for k, v in res['C_clips'][c].items() if k != 'worst'}, flush=True)
json.dump(res, open(OUT / 'verify_results.json', 'w'), indent=1, default=lambda x: x.item() if hasattr(x, 'item') else float(x))
