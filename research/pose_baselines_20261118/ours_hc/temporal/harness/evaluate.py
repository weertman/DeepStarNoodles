#!/usr/bin/env python3
"""Temporal evaluation harness: is a method more stable, and is it still accurate?

python evaluate.py --method NAME --preds_pseudo P.json --preds_clips DIR [--ref h9] [--out results/NAME/metrics.json]
                   [--pseudo_dir pseudo] [--clips flip_i2,sleepy_t04A,...] [--nproc 16]

Prediction files: {uid: [polyline, ...]} with polylines as lists of [x, y] in that frame's 512-px crop pixels
(base -> tip preferred; either direction is scored the same). An entry may instead be {"arms": [...], "ids": [...]}
with one integer track id per arm (optional; enables own-identity metrics). Every uid must be present.
  --preds_pseudo: uids of pseudo/labels.jsonl (e.g. s012_07).  --preds_clips: a directory with <clip>.json for any
  subset of the clips (uids of that clip's frames.jsonl, detected frames only). Either may be omitted.
Reference (--ref, default h9) predictions are read from cache/<ref>/ (pseudo_preds.json, clips/<clip>.json);
method - ref differences carry paired cluster-bootstrap 95% CIs (pseudo: clusters = split_group_id of the source
crop; clips: contiguous time blocks of 20 (flip) / 30 (sleepy) transitions).

PSEUDO-VIDEO (labelled, known motion):
  accuracy: paper matcher (deepstarnoodles.evaluate_decode.match_arms, greedy, Chamfer <= 8 / 4 px) on every frame,
    pooled P/R/F1 (all frames, frame 0 only, per regime), arm-count MAE vs GT.
  stability: |dn| (GT count is constant, so every change is an error); link events on predictions mapped back to the
    canonical frame by the exact inverse affine (no ICP; the slow per-arm bend is true motion, its GT floor is
    reported); det_flicker = matched<->unmatched switches of a GT arm per 100 GT-arm transitions; dup = FP arms lying
    along a real arm (one-sided mean distance <= 8 px to a GT arm or a matched prediction) per 100 GT arm-frames and
    dup_blink = |change in dup count| per 100 GT arm-frames; err jitter = |change of the tip/base error vector|
    (prediction - GT, canonical px) for GT arms matched in both frames (exact, bend included in GT);
    idsw_linker = changes of the canonical-linker track id of the prediction matched to a GT arm per 100 matched
    GT-arm transitions (and idsw_own with the method's own ids when given).
REAL CLIPS (unlabelled): metrics of ours_hc/temporal_baseline/temporal.py (ICP + Hungarian linking, gate 16 crop px):
  |dn|, count change fraction, count variance in 30-s windows at rest and in bootstrap blocks, unlinked and
  appear/vanish/split/merge/jump events per 100 arm-frames, tracks, residual tip/base/length/Chamfer jitter (src px).
Output: metrics json + one summary line (printed last) with a verdict:
  ACCURACY: 'ok' unless pseudo F1@8 or F1@4 drops by more than 0.005 with a CI excluding 0 ('LOSS').
  STABILITY: 'better' / 'worse' / 'same' from the pseudo |dn|, events/100 and the clip |dn|, events/100.
"""
import argparse, json, os, pickle, sys, time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (ROOT, CACHE, CLIP_DIRS, KINDS, available_clips, clip_cfg, clip_frames, load_arms, load_ids,  # noqa: E402
                    resample, arc_length, one_sided, apply_affine, inv_affine, transition, track_lengths, block_boot,
                    match_arms)

TOLS = (8.0, 4.0)
REST_ACT = 2.0


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def orient(pred, gt):
    direct = np.linalg.norm(pred[0] - gt[0]) + np.linalg.norm(pred[-1] - gt[-1])
    flipped = np.linalg.norm(pred[0] - gt[-1]) + np.linalg.norm(pred[-1] - gt[0])
    return pred[::-1] if flipped < direct else pred


# ------------------------------------------------------------------------------------------------ pseudo-video
def eval_seq(args):
    """All per-frame and per-transition quantities of one pseudo sequence for one prediction set."""
    rows, entries = args
    T = len(rows)
    fr = []
    for r, e in zip(rows, entries):
        P = load_arms(e); ids = load_ids(e)
        G = [np.asarray(g, np.float64) for g in r['arms_gt']]
        Minv = inv_affine(np.asarray(r['M']))
        m8 = match_arms(P, G, 8.0); m4 = match_arms(P, G, 4.0)
        g2p = {j: i for i, j, _ in m8['matches']}
        Pc = [resample(apply_affine(Minv, p), 2.0) for p in P]            # canonical (bend not removed)
        Gc = [apply_affine(Minv, g) for g in G]
        matched_pred = set(g2p.values())
        dup = frag = 0            # FP along an already-detected arm (dup) / along a missed GT arm (frag)
        for i, p in enumerate(P):
            if i in matched_pred:
                continue
            pr = resample(p, 2.0)
            refs = [G[j] for j in g2p] + [P[k] for k in matched_pred]
            if refs and min(one_sided(pr, x) for x in refs) <= 8.0:
                dup += 1
            elif any(one_sided(pr, G[j]) <= 8.0 for j in range(len(G)) if j not in g2p):
                frag += 1
        # error vectors (canonical px) of matched GT arms
        err = {}
        for j, i in g2p.items():
            po = orient(P[i], G[j])
            a, b = apply_affine(Minv, po[[0, -1]]), Gc[j][[0, -1]]
            err[j] = (a[0] - b[0], a[1] - b[1])
        fr.append(dict(n=len(P), ngt=len(G), frag=frag, tp8=m8['tp'], fp8=m8['fp'], fn8=m8['fn'], tp4=m4['tp'], fp4=m4['fp'], fn4=m4['fn'],
                       g2p=g2p, dup=dup, err=err, Pc=Pc, ids=ids, Gc2=[resample(g, 2.0) for g in Gc]))
    recs = [transition(fr[t]['Pc'], fr[t + 1]['Pc'], 1.0, align='none') for t in range(T - 1)]
    lengths = track_lengths([f['n'] for f in fr], recs)
    # linker track ids per frame (replay of track_lengths)
    tid, prev, nxt = [], None, 0
    for t in range(T):
        ids = [-1] * fr[t]['n']
        if t > 0:
            for i, j in recs[t - 1]['links']:
                ids[j] = prev[i]
        for j in range(len(ids)):
            if ids[j] < 0:
                ids[j] = nxt; nxt += 1
        tid.append(ids); prev = ids
    out = defaultdict(float)
    for f in fr:
        for k in ('tp8', 'fp8', 'fn8', 'tp4', 'fp4', 'fn4', 'dup', 'frag'):
            out[k] += f[k]
        out['cnt_abs_err'] += abs(f['n'] - f['ngt']); out['frames'] += 1; out['gt_armframes'] += f['ngt']
        out['cnt_exact'] += int(f['n'] == f['ngt'])
    f0 = fr[0]
    for k in ('tp8', 'fp8', 'fn8', 'tp4', 'fp4', 'fn4'):
        out[f'f0_{k}'] = f0[k]
    tipj, basej = [], []
    for t in range(T - 1):
        a, b, rc = fr[t], fr[t + 1], recs[t]
        out['trans'] += 1; out['dn'] += abs(b['n'] - a['n']); out['dn_change'] += int(b['n'] != a['n'])
        out['armf'] += (a['n'] + b['n']) / 2
        out['unlinked'] += (a['n'] - len(rc['links'])) + (b['n'] - len(rc['links']))
        for e in rc['events']:
            out[f"ev_{e['kind']}"] += 1
        for k in ('tip', 'base', 'dlen', 'ch'):
            out[f'res_{k}'] += sum(rc[k])
        out['n_links'] += len(rc['links'])
        out['dup_blink'] += abs(b['dup'] - a['dup'])
        out['gt_trans'] += a['ngt']
        for j in range(a['ngt']):
            ma, mb = j in a['g2p'], j in b['g2p']
            out['det_flicker'] += int(ma != mb)
            if ma and mb:
                out['matched_trans'] += 1
                ea, eb = np.array(a['err'][j]), np.array(b['err'][j])
                basej.append(float(np.linalg.norm(eb[0] - ea[0]))); tipj.append(float(np.linalg.norm(eb[1] - ea[1])))
                out['idsw_linker'] += int(tid[t][a['g2p'][j]] != tid[t + 1][b['g2p'][j]])
                if a['ids'] is not None and b['ids'] is not None:
                    out['idsw_own'] += int(a['ids'][a['g2p'][j]] != b['ids'][b['g2p'][j]]); out['idsw_own_n'] += 1
    out['err_tip_sum'] = float(np.sum(tipj)); out['err_base_sum'] = float(np.sum(basej))
    out['n_tracks'] = len(lengths); out['track_armframes'] = float(lengths.sum())
    out['tipj'] = tipj; out['basej'] = basej
    return dict(out)


def gt_floor(rows):
    """Residual tip displacement of the GT itself after the exact inverse affine (= the bend motion)."""
    Gc = [[resample(apply_affine(inv_affine(np.asarray(r['M'])), np.asarray(g)), 2.0) for g in r['arms_gt']] for r in rows]
    tips = []
    for t in range(len(rows) - 1):
        rc = transition(Gc[t], Gc[t + 1], 1.0, align='none')
        tips += rc['tip']
    return tips


def pseudo_units(preds, labels, nproc):
    seqs = defaultdict(list)
    for r in labels:
        seqs[r['seq']].append(r)
    names = sorted(seqs)
    miss = [r['uid'] for r in labels if r['uid'] not in preds]
    if miss:
        sys.exit(f'{len(miss)} pseudo uids missing, e.g. {miss[:3]}')
    jobs = [(sorted(seqs[s], key=lambda r: r['t']), [preds[r['uid']] for r in sorted(seqs[s], key=lambda r: r['t'])]) for s in names]
    with Pool(nproc) as pool:
        U = pool.map(eval_seq, jobs, chunksize=2)
    meta = [dict(seq=s, regime=seqs[s][0]['regime'], group=seqs[s][0]['split_group_id'], family=seqs[s][0]['source_family'],
                 stratum=seqs[s][0]['stratum'])
            for s in names]
    return U, meta


def dv(a, b):
    return a / b if b else float('nan')


def pseudo_summary(U, meta, sel=None):
    idx = [k for k in range(len(U)) if sel is None or sel(meta[k])]
    S = defaultdict(float)
    for k in idx:
        for key, v in U[k].items():
            if not isinstance(v, list):
                S[key] += v
    tipj = np.concatenate([U[k]['tipj'] for k in idx] + [[]]); basej = np.concatenate([U[k]['basej'] for k in idx] + [[]])
    d = {}
    for tol in (8, 4):
        p, r, f = prf(S[f'tp{tol}'], S[f'fp{tol}'], S[f'fn{tol}'])
        d[f'P@{tol}'], d[f'R@{tol}'], d[f'F1@{tol}'] = p, r, f
        d[f'F1@{tol}_frame0'] = prf(S[f'f0_tp{tol}'], S[f'f0_fp{tol}'], S[f'f0_fn{tol}'])[2]
    d['count_mae'] = dv(S['cnt_abs_err'], S['frames']); d['count_exact'] = dv(S['cnt_exact'], S['frames'])
    d['count_absdiff'] = dv(S['dn'], S['trans']); d['count_change_frac'] = dv(S['dn_change'], S['trans'])
    d['unlinked_per100'] = 100 * dv(S['unlinked'], S['armf'])
    for k in KINDS:
        d[f'{k}_per100'] = 100 * dv(S[f'ev_{k}'], S['armf'])
    d['events_per100'] = sum(d[f'{k}_per100'] for k in KINDS)
    d['det_flicker_per100'] = 100 * dv(S['det_flicker'], S['gt_trans'])
    d['dup_per100'] = 100 * dv(S['dup'], S['gt_armframes']); d['frag_per100'] = 100 * dv(S['frag'], S['gt_armframes']); d['dup_blink_per100'] = 100 * dv(S['dup_blink'], S['gt_trans'])
    d['fp_per_frame'] = dv(S['fp8'], S['frames'])
    d['err_tip_jitter_mean'] = float(tipj.mean()) if len(tipj) else None
    d['err_tip_jitter_median'] = float(np.median(tipj)) if len(tipj) else None
    d['err_tip_jitter_p90'] = float(np.percentile(tipj, 90)) if len(tipj) else None
    d['err_base_jitter_mean'] = float(basej.mean()) if len(basej) else None
    for k in ('tip', 'base', 'dlen', 'ch'):
        d[f'res_{k}_mean'] = S[f'res_{k}'] / S['n_links'] if S['n_links'] else None
    d['idsw_linker_per100'] = 100 * dv(S['idsw_linker'], S['matched_trans']) if S['matched_trans'] else None
    d['idsw_own_per100'] = 100 * dv(S['idsw_own'], S['idsw_own_n']) if S['idsw_own_n'] else None
    d['track_len_mean'] = dv(S['track_armframes'], S['n_tracks']) if S['n_tracks'] else None
    d['sequences'] = len(idx); d['frames'] = int(S['frames'])
    return d


PSEUDO_CMP = {   # name: (num key, den key, scale)
    'F1@8': ('2tp8', 'f1den8', 1), 'F1@4': ('2tp4', 'f1den4', 1), 'R@8': ('tp8', 'gtn8', 1), 'P@8': ('tp8', 'pn8', 1),
    'count_absdiff': ('dn', 'trans', 1), 'events_per100': ('ev_all', 'armf', 100), 'unlinked_per100': ('unlinked', 'armf', 100),
    'split_per100': ('ev_split', 'armf', 100), 'merge_per100': ('ev_merge', 'armf', 100),
    'appear_per100': ('ev_appear', 'armf', 100), 'vanish_per100': ('ev_vanish', 'armf', 100), 'jump_per100': ('ev_jump', 'armf', 100),
    'det_flicker_per100': ('det_flicker', 'gt_trans', 100), 'dup_blink_per100': ('dup_blink', 'gt_trans', 100),
    'dup_per100': ('dup', 'gt_armframes', 100), 'err_tip_jitter_mean': ('err_tip_sum', 'matched_trans', 1),
    'idsw_linker_per100': ('idsw_linker', 'matched_trans', 100)}


def _unit_vec(u, key):
    if key == '2tp8': return 2 * u.get('tp8', 0)
    if key == '2tp4': return 2 * u.get('tp4', 0)
    if key == 'f1den8': return 2 * u.get('tp8', 0) + u.get('fp8', 0) + u.get('fn8', 0)
    if key == 'f1den4': return 2 * u.get('tp4', 0) + u.get('fp4', 0) + u.get('fn4', 0)
    if key == 'gtn8': return u.get('tp8', 0) + u.get('fn8', 0)
    if key == 'pn8': return u.get('tp8', 0) + u.get('fp8', 0)
    if key == 'ev_all': return sum(u.get(f'ev_{k}', 0) for k in KINDS)
    return u.get(key, 0)


def pseudo_compare(U, R, meta):
    grp = np.array([m['group'] for m in meta])
    out = {}
    for name, (nk, dk, sc) in PSEUDO_CMP.items():
        x = [np.array([_unit_vec(u, k) for u in V], float) for V in (U, R) for k in (nk, dk)]
        b = block_boot(sc * x[0], x[1], sc * x[2], x[3], grp)
        out[name] = b
    return out


# ------------------------------------------------------------------------------------------------ real clips
def to_src(a, c):
    return a * (c['side'] / 512.0) + np.array([c['left'], c['top']])


def _clip_trans(args):
    A, B, side = args
    return transition(A, B, side / 512.0, align='icp')


def activity(clip):
    """Method-independent image motion per transition (as temporal.py), cached."""
    p = CACHE / 'activity' / f'{clip}.npy'
    if p.exists():
        return np.load(p)
    fr = clip_frames(clip); cfg = clip_cfg(clip)
    times = np.array([f['time_s'] for f in fr])
    trans = [t for t in range(len(fr) - 1) if abs(times[t + 1] - times[t] - cfg['dt']) < 1e-6]
    acts = []
    yy, xx = np.mgrid[:512, :512]
    circ = (xx - 256) ** 2 + (yy - 256) ** 2 <= 200 ** 2
    for t in trans:
        a = cv2.imread(fr[t]['image_abs'], cv2.IMREAD_GRAYSCALE).astype(np.float32)
        b = cv2.imread(fr[t + 1]['image_abs'], cv2.IMREAD_GRAYSCALE).astype(np.float32)
        c0, c1 = fr[t]['crop'], fr[t + 1]['crop']
        s = c0['side'] / c1['side']
        ox = (c0['left'] - c1['left']) * 512 / c1['side']; oy = (c0['top'] - c1['top']) * 512 / c1['side']
        M = np.array([[s, 0, ox], [0, s, oy]], np.float32)
        bw = cv2.warpAffine(b, M, (512, 512), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderValue=-1)
        ok = (bw >= 0) & circ
        acts.append(float(np.abs(a[ok] - bw[ok]).mean()))
    p.parent.mkdir(parents=True, exist_ok=True); np.save(p, np.array(acts))
    return np.array(acts)


def clip_units(preds, clip, pool):
    fr = clip_frames(clip); cfg = clip_cfg(clip); F = len(fr)
    miss = [f['uid'] for f in fr if f['uid'] not in preds]
    if miss:
        sys.exit(f'{clip}: {len(miss)} uids missing, e.g. {miss[:3]}')
    times = np.array([f['time_s'] for f in fr])
    trans = [t for t in range(F - 1) if abs(times[t + 1] - times[t] - cfg['dt']) < 1e-6]
    sa = [[resample(to_src(a, f['crop']), 2.0) for a in load_arms(preds[f['uid']])] for f in fr]
    recs = pool.map(_clip_trans, [(sa[t], sa[t + 1], fr[t]['crop']['side']) for t in trans], chunksize=4)
    n = np.array([len(x) for x in sa], float)
    tmap = {t: k for k, t in enumerate(trans)}
    full = [recs[tmap[t]] if t in tmap else None for t in range(F - 1)]
    lengths = track_lengths([len(x) for x in sa], full)
    sides = np.array([fr[t]['crop']['side'] / 512.0 for t in trans])
    U = dict(n=n, trans=np.array(trans), dn=np.array([abs(n[t + 1] - n[t]) for t in trans]),
             armf=np.array([(r['nA'] + r['nB']) / 2 for r in recs]),
             unl=np.array([(r['nA'] - len(r['links'])) + (r['nB'] - len(r['links'])) for r in recs], float),
             nl=np.array([len(r['links']) for r in recs], float), lengths=lengths, sides=sides,
             **{f'ev_{k}': np.array([sum(e['kind'] == k for e in r['events']) for r in recs], float) for k in KINDS},
             **{f'sum_{k}': np.array([sum(r[k]) for r in recs]) for k in ('tip', 'base', 'dlen', 'ch')},
             **{f'sumcrop_{k}': np.array([sum(r[k]) / s for r, s in zip(recs, sides)]) for k in ('tip', 'base')},
             rot=np.array([r['rot_deg'] for r in recs]), tr=np.array([r['trans'] for r in recs]))
    U['ev_all'] = sum(U[f'ev_{k}'] for k in KINDS)
    return U


def clip_summary(U, clip):
    cfg = clip_cfg(clip); n = U['n']; F = len(n); trans = U['trans']
    acts = activity(clip)
    wlen = int(round(30 / cfg['dt']))
    wins = [list(range(s, min(F, s + wlen))) for s in range(0, F, wlen)]
    wins = [w for w in wins if len(w) >= wlen // 2]
    wact = [np.median([acts[k] for k, t in enumerate(trans) if w[0] <= t < w[-1]] or [np.nan]) for w in wins]
    rest = [k for k, a in enumerate(wact) if a < REST_ACT]
    blk = trans // cfg['block']
    bv = [float(np.var(n[np.r_[trans[blk == b], trans[blk == b][-1] + 1]])) for b in np.unique(blk)]
    A = U['armf'].sum()
    d = {'frames': F, 'transitions': len(trans), 'count_mean': float(n.mean()), 'count_absdiff': float(U['dn'].mean()),
         'count_change_frac': float((U['dn'] > 0).mean()),
         'count_var_30s_rest': float(np.mean([np.var(n[wins[k]]) for k in rest])) if rest else None,
         'rest_windows': f'{len(rest)}/{len(wins)}', 'count_var_block': float(np.mean(bv)),
         'unlinked_per100': float(100 * U['unl'].sum() / A),
         **{f'{k}_per100': float(100 * U[f'ev_{k}'].sum() / A) for k in KINDS},
         'events_per100': float(100 * U['ev_all'].sum() / A),
         'n_tracks': int(len(U['lengths'])), 'track_len_mean': float(U['lengths'].mean()),
         **{f'{k}_mean_srcpx': float(U[f'sum_{k}'].sum() / U['nl'].sum()) for k in ('tip', 'base', 'dlen', 'ch')},
         **{f'{k}_mean_croppx': float(U[f'sumcrop_{k}'].sum() / U['nl'].sum()) for k in ('tip', 'base')},
         'rot_deg_abs_median': float(np.nanmedian(np.abs(U['rot']))), 'activity_median': float(np.median(acts))}
    return d


CLIP_CMP = {'count_absdiff': ('dn', None, 1), 'events_per100': ('ev_all', 'armf', 100), 'unlinked_per100': ('unl', 'armf', 100),
            'split_per100': ('ev_split', 'armf', 100), 'merge_per100': ('ev_merge', 'armf', 100),
            'appear_per100': ('ev_appear', 'armf', 100), 'vanish_per100': ('ev_vanish', 'armf', 100),
            'jump_per100': ('ev_jump', 'armf', 100), 'tip_mean_srcpx': ('sum_tip', 'nl', 1), 'base_mean_srcpx': ('sum_base', 'nl', 1)}


def clip_compare(U, R, clip):
    blk = U['trans'] // clip_cfg(clip)['block']
    out = {}
    for name, (nk, dk, sc) in CLIP_CMP.items():
        one = np.ones(len(blk))
        out[name] = block_boot(sc * U[nk], U[dk] if dk else one, sc * R[nk], R[dk] if dk else one, blk)
    return out


# ------------------------------------------------------------------------------------------------ main
def cached(key, src, fn):
    """Memoise reference units on (source path, mtime, size)."""
    st = os.stat(src); p = HERE / 'results' / '_unitcache' / f'{key}.pkl'
    sig = (str(src), st.st_mtime_ns, st.st_size)
    if p.exists():
        with open(p, 'rb') as f:
            s, v = pickle.load(f)
        if s == sig:
            return v
    v = fn(); p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'wb') as f:
        pickle.dump((sig, v), f)
    return v


def fmt(x, nd=3):
    return 'NA' if x is None else f'{x:.{nd}f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True); ap.add_argument('--preds_pseudo'); ap.add_argument('--preds_clips')
    ap.add_argument('--ref', default='h9'); ap.add_argument('--out'); ap.add_argument('--pseudo_dir', default='pseudo')
    ap.add_argument('--clips', default=None, help='comma list; default all available with a prediction file')
    ap.add_argument('--nproc', type=int, default=16)
    a = ap.parse_args()
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    t0 = time.time()
    res = {'method': a.method, 'ref': a.ref, 'pseudo': None, 'clips': {}}
    line = [a.method]
    pdir = Path(a.pseudo_dir) if Path(a.pseudo_dir).is_absolute() else HERE / a.pseudo_dir
    verdict_acc, stab_votes = 'n/a', []
    if a.preds_pseudo:
        labels = [json.loads(l) for l in open(pdir / 'labels.jsonl')]
        preds = json.load(open(a.preds_pseudo))
        U, meta = pseudo_units(preds, labels, a.nproc)
        ps = {'all': pseudo_summary(U, meta)}
        for rg in ('rest', 'move'):
            ps[rg] = pseudo_summary(U, meta, lambda m, rg=rg: m['regime'] == rg)
        for st in ('3-7', '8-12', '13+'):
            ps[f'arms_{st}'] = pseudo_summary(U, meta, lambda m, st=st: m['stratum'].endswith('|' + st))
            for rg in ('rest', 'move'):
                ps[f'{rg}_arms_{st}'] = pseudo_summary(U, meta, lambda m, st=st, rg=rg: m['stratum'].endswith('|' + st) and m['regime'] == rg)
        for fam in sorted({m['family'] for m in meta}):
            ps[f'family_{fam}'] = pseudo_summary(U, meta, lambda m, fam=fam: m['family'] == fam)
        gt_tips = cached(f'gtfloor_{pdir.name}', pdir / 'labels.jsonl',
                         lambda: gt_floor_all(labels))
        ps['gt_floor_res_tip_mean'] = float(np.mean(gt_tips)) if len(gt_tips) else None
        rp = CACHE / a.ref / f'{pdir.name}_preds.json'
        if rp.exists() and Path(a.preds_pseudo).resolve() != rp.resolve():
            R, _ = cached(f'{a.ref}_{pdir.name}', rp, lambda: pseudo_units(json.load(open(rp)), labels, a.nproc))
            ps['vs_ref'] = pseudo_compare(U, R, meta)
            ps['vs_ref_rest'] = pseudo_compare([u for u, m in zip(U, meta) if m['regime'] == 'rest'],
                                               [u for u, m in zip(R, meta) if m['regime'] == 'rest'],
                                               [m for m in meta if m['regime'] == 'rest'])
            ps['vs_ref_move'] = pseudo_compare([u for u, m in zip(U, meta) if m['regime'] == 'move'],
                                               [u for u, m in zip(R, meta) if m['regime'] == 'move'],
                                               [m for m in meta if m['regime'] == 'move'])
            loss = [k for k in ('F1@8', 'F1@4') if ps['vs_ref'][k]['diff'] < -0.005 and ps['vs_ref'][k]['sig']]
            verdict_acc = 'LOSS(' + ','.join(loss) + ')' if loss else 'ok'
            for k in ('count_absdiff', 'events_per100'):
                v = ps['vs_ref'][k]; stab_votes.append(-1 if (v['sig'] and v['diff'] < 0) else 1 if (v['sig'] and v['diff'] > 0) else 0)
        res['pseudo'] = ps
        s = ps['all']
        line.append(f"pseudo F1@8 {s['F1@8']:.4f} F1@4 {s['F1@4']:.4f} (f0 {s['F1@8_frame0']:.4f}) |dn| {s['count_absdiff']:.3f} "
                    f"ev/100 {s['events_per100']:.2f} detflk {s['det_flicker_per100']:.2f} dupblk {s['dup_blink_per100']:.2f} "
                    f"tipjit {fmt(s['err_tip_jitter_mean'], 2)}")
    if a.preds_clips:
        cd = Path(a.preds_clips)
        clips = a.clips.split(',') if a.clips else [c for c in available_clips() if (cd / f'{c}.json').exists()]
        parts = []
        with Pool(a.nproc) as pool:
            for c in clips:
                preds = json.load(open(cd / f'{c}.json'))
                U = clip_units(preds, c, pool)
                d = clip_summary(U, c)
                rp = CACHE / a.ref / 'clips' / f'{c}.json'
                if rp.exists() and (cd / f'{c}.json').resolve() != rp.resolve():
                    R = cached(f'{a.ref}_clip_{c}', rp, lambda: clip_units(json.load(open(rp)), c, pool))
                    d['vs_ref'] = clip_compare(U, R, c)
                    for k in ('count_absdiff', 'events_per100'):
                        v = d['vs_ref'][k]; stab_votes.append(-1 if (v['sig'] and v['diff'] < 0) else 1 if (v['sig'] and v['diff'] > 0) else 0)
                res['clips'][c] = d
                parts.append(f"{c} |dn| {d['count_absdiff']:.3f} ev {d['events_per100']:.2f}")
        line.append('clips ' + '; '.join(parts))
    if stab_votes:
        verdict_stab = 'better' if sum(v < 0 for v in stab_votes) > sum(v > 0 for v in stab_votes) and sum(v > 0 for v in stab_votes) == 0 else \
            'worse' if sum(v > 0 for v in stab_votes) > sum(v < 0 for v in stab_votes) else 'mixed' if any(stab_votes) else 'same'
        verdict_stab += f" ({sum(v < 0 for v in stab_votes)} sig better / {sum(v > 0 for v in stab_votes)} sig worse of {len(stab_votes)} vs {a.ref})"
    else:
        verdict_stab = 'n/a'
    res['verdict'] = {'accuracy': verdict_acc, 'stability': verdict_stab}
    line.append(f'ACCURACY {verdict_acc} STABILITY {verdict_stab}')
    out = Path(a.out) if a.out else HERE / 'results' / a.method / 'metrics.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    res['summary_line'] = ' | '.join(line); res['seconds'] = round(time.time() - t0, 1)
    json.dump(res, open(out, 'w'), indent=1, default=float)
    print(res['summary_line'])


def gt_floor_all(labels):
    seqs = defaultdict(list)
    for r in labels:
        seqs[r['seq']].append(r)
    tips = []
    for s in sorted(seqs):
        tips += gt_floor(sorted(seqs[s], key=lambda r: r['t']))
    return tips


if __name__ == '__main__':
    main()
