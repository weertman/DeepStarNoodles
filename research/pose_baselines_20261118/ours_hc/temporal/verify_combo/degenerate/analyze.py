#!/usr/bin/env python3
"""Degenerate / harmful behaviour of the combination on the 6 real clips (no GT; reference = raw H9 kept arms).
Reads runs/<clip>.pkl from run_combo.py. Writes analysis.json and moments.json (candidate worst moments).

Distances are symmetric Chamfer in crop px (512-px crop) unless stated. Motion between frames t -> t+1 is the
smoother's own pairwise rigid ICP (source px), used to carry curves across frames.
"""
import json, pickle, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

T = Path('$CAMPAIGN/ours_hc/temporal')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(T / 'harness'))
from common import resample  # noqa: E402

CLIPS = ['flip_i2', 'sleepy_t04A', 'flip_i3_R1W1', 'flip_i9_R3W1', 'sleepy_t04B', 'sleepy_t06C']
MATCH = 8.0


def to_src(p, c):
    return p * (c['side'] / 512.0) + np.array([c['left'], c['top']])


def to_crop(p, c):
    return (p - np.array([c['left'], c['top']])) * (512.0 / c['side'])


def happly(M, p):
    return p @ M[:2, :2].T + M[:2, 2]


def ch(a, b):
    a = resample(a, 2.0); b = resample(b, 2.0)
    da, _ = cKDTree(b).query(a); db, _ = cKDTree(a).query(b)
    return 0.5 * (da.mean() + db.mean())


def min_ch(a, Bs):
    return min([ch(a, b) for b in Bs], default=np.inf)


def resample_n(p, n=100):
    p = np.asarray(p, np.float64)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    keep = np.concatenate([[True], seg > 1e-12])
    s = np.linspace(0, cum[-1], n)
    return np.stack([np.interp(s, cum[keep], p[keep, 0]), np.interp(s, cum[keep], p[keep, 1])], 1)


def sample_map(m, p):
    """Bilinear sample of an 80x80 map (stride 6.4 crop px, pixel centres at (i+0.5)*6.4) along a curve."""
    s = 512.0 / m.shape[0]
    x = p[:, 0] / s - 0.5; y = p[:, 1] / s - 0.5
    x = np.clip(x, 0, m.shape[1] - 1.001); y = np.clip(y, 0, m.shape[0] - 1.001)
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int); fx = x - x0; fy = y - y0
    v = (m[y0, x0] * (1 - fx) * (1 - fy) + m[y0, x0 + 1] * fx * (1 - fy) + m[y0 + 1, x0] * (1 - fx) * fy
         + m[y0 + 1, x0 + 1] * fx * fy)
    return v


def sig(x):
    return 1 / (1 + np.exp(-x))


def warp(rec, p, t0, t1):
    """Carry a crop-px curve from frame t0 to frame t1 (t1 > t0, same segment) with the pairwise transforms."""
    F = rec['frames']
    q = to_src(p, F[t0]['crop'])
    for t in range(t0, t1):
        q = happly(rec['Ts'][t], q)
    return to_crop(q, F[t1]['crop'])


def analyze(name):
    rec = pickle.load(open(HERE / 'runs' / f'{name}.pkl', 'rb'))
    F = rec['frames']; n = len(F); contig = rec['contig']
    dt = rec['ctx']['dt']
    res = dict(n_frames=n, dt=dt)
    moments = []
    # ---------------------------------------------------------------- A. what each combo arm is made of
    cat = Counter(); low_rows = []; ghost_frames = Counter(); stacked_frames = Counter()
    on_h9, on_low = [], []
    h9_dup = 0; combo_dup = 0
    for t, f in enumerate(F):
        kept = set(int(k) for k in f['h9_k'])
        cl = sig(f['centreline'].astype(np.float64))
        for p in f['h9']:
            on_h9.append(float(sample_map(cl, resample(p, 2.0)).mean()))
        for a in range(len(f['h9'])):
            for b in range(a + 1, len(f['h9'])):
                if ch(f['h9'][a], f['h9'][b]) < 12: h9_dup += 1
        for a in range(len(f['combo'])):
            for b in range(a + 1, len(f['combo'])):
                if ch(f['combo'][a], f['combo'][b]) < 12: combo_dup += 1
        for i, (p, j) in enumerate(zip(f['combo'], f['combo_j'])):
            m = f['byte_meta'][j]; k = m['k']; s = m['s']
            if k in kept:
                c = 'h9_kept'
            elif s >= 0.31:
                c = 'hi_not_h9_kept'
            else:
                c = 'low_score'
            cat[c] += 1
            if c == 'h9_kept':
                continue
            dh9 = min_ch(p, f['h9'])
            doth = min_ch(p, [q for ii, q in enumerate(f['combo']) if ii != i])
            clv = float(sample_map(cl, resample(p, 2.0)).mean())
            if c == 'low_score':
                on_low.append(clv)
            ghost = dh9 > MATCH            # not on any H9 arm of this frame
            stacked = doth < 12.0          # within 12 px of another emitted arm (near-parallel copy)
            low_rows.append(dict(t=t, time_s=f['time_s'], cat=c, s=s, s_ema=m['s_ema'], d_h9=round(dh9, 2),
                                 d_other=round(doth, 2), centreline=round(clv, 3), ghost=bool(ghost), stacked=bool(stacked)))
            if ghost:
                ghost_frames[t] += 1
            if stacked:
                stacked_frames[t] += 1
    n_arms = sum(cat.values())
    lows = [r for r in low_rows if r['cat'] == 'low_score']
    res['arms'] = dict(total=n_arms, h9_total=sum(len(f['h9']) for f in F), **cat)
    res['low_score'] = dict(
        n=len(lows), per100=round(100 * len(lows) / n_arms, 2),
        frames_with=sum(1 for t in range(n) if any(r['t'] == t for r in lows)),
        score_q=[round(float(x), 3) for x in np.percentile([r['s'] for r in lows], [0, 10, 50, 90])] if lows else None,
        not_on_h9arm=sum(r['ghost'] for r in lows), stacked=sum(r['stacked'] for r in lows),
        ghost_and_stacked=sum(r['ghost'] and r['stacked'] for r in lows))
    allx = [r for r in low_rows]
    gh = [r for r in allx if r['ghost']]
    res['ghosts_all_nonH9'] = dict(
        n=len(gh), per100=round(100 * len(gh) / n_arms, 2), frames_with=len(ghost_frames),
        frac_frames=round(len(ghost_frames) / n, 3), max_per_frame=max(ghost_frames.values(), default=0),
        frames_with_ge2=sum(v >= 2 for v in ghost_frames.values()),
        stacked_ghosts=sum(r['stacked'] for r in gh), lowscore_ghosts=sum(r['cat'] == 'low_score' for r in gh),
        lowscore_ghost_score_min=min([r['s'] for r in gh if r['cat'] == 'low_score'], default=None))
    res['near_dup_pairs_lt12px'] = dict(h9=h9_dup, combo=combo_dup)
    res['centreline_mean_on_curve'] = dict(
        h9_kept_median=round(float(np.median(on_h9)), 3), h9_kept_p10=round(float(np.percentile(on_h9, 10)), 3),
        low_score_median=round(float(np.median(on_low)), 3) if on_low else None,
        low_score_frac_below_h9_p10=round(float(np.mean(np.array(on_low) < np.percentile(on_h9, 10))), 3) if on_low else None)
    # ghost runs (consecutive frames with >= 1 ghost)
    runs, cur = [], 0
    for t in range(n):
        if ghost_frames.get(t, 0):
            cur += 1
        elif cur:
            runs.append(cur); cur = 0
    if cur: runs.append(cur)
    res['ghosts_all_nonH9']['run_lengths'] = dict(Counter(runs))
    for t, v in ghost_frames.items():
        rows = [r for r in gh if r['t'] == t]
        moments.append(dict(clip=name, t=t, time_s=F[t]['time_s'], kind='ghost', sev=v + 0.5 * sum(r['stacked'] for r in rows)
                            + sum(max(0, r['d_h9'] - 8) for r in rows) / 20, detail=rows))
    # ---------------------------------------------------------------- B/C. H9 onsets / offsets and the combo's response
    def present(arms, p):
        return min_ch(p, arms) <= MATCH

    onsets, offsets = [], []
    for t in range(n):
        f = F[t]
        for a, p in enumerate(f['h9']):
            # onset: absent from H9 in t-1 and t-2 (carried by ICP), kept again at t+1
            if t >= 2 and contig[t - 1] and contig[t - 2]:
                back1 = [warp(rec, q, t - 1, t) for q in F[t - 1]['h9']]
                back2 = [warp(rec, q, t - 2, t) for q in F[t - 2]['h9']]
                if not present(back1, p) and not present(back2, p):
                    lag = None; ok_persist = False
                    if t + 1 < n and contig[t]:
                        ok_persist = present(F[t + 1]['h9'], warp(rec, p, t, t + 1))
                    if ok_persist:
                        cur = p; tt = t; lag = None
                        while tt < n and tt - t <= 6:
                            if present(F[tt]['combo'], cur):
                                lag = tt - t; break
                            if tt + 1 >= n or not contig[tt]:
                                break
                            nxt = warp(rec, cur, tt, tt + 1)
                            cand = [q for q in F[tt + 1]['h9'] if ch(q, nxt) <= MATCH]
                            cur = min(cand, key=lambda q: ch(q, nxt)) if cand else nxt
                            tt += 1
                        border = bool((p < 12).any() or (p > 500).any())
                        onsets.append(dict(t=t, time_s=f['time_s'], lag=lag, border=border))
            # offset: kept at t, absent from H9 at t+1 and t+2
            if t + 2 < n and contig[t] and contig[t + 1]:
                f1 = warp(rec, p, t, t + 1); f2 = warp(rec, p, t, t + 2)
                if not present(F[t + 1]['h9'], f1) and not present(F[t + 2]['h9'], f2):
                    # did H9 come back within 6 frames? (dip) else a real disappearance (or permanent H9 loss)
                    back = None
                    for g in range(3, 7):
                        if t + g < n and all(contig[t:t + g]):
                            if present(F[t + g]['h9'], warp(rec, p, t, t + g)):
                                back = g; break
                    persist = 0
                    for g in range(1, 7):
                        if t + g < n and all(contig[t:t + g]) and present(F[t + g]['combo'], warp(rec, p, t, t + g)):
                            persist = g
                        else:
                            break
                    border = bool((p < 12).any() or (p > 500).any())
                    offsets.append(dict(t=t, time_s=f['time_s'], back=back, persist=persist, border=border))
    lagc = Counter('never<=6' if o['lag'] is None else o['lag'] for o in onsets)
    res['h9_onsets'] = dict(n=len(onsets), lag_counts={str(k): v for k, v in sorted(lagc.items(), key=lambda x: str(x[0]))},
                            late_ge1=sum(1 for o in onsets if o['lag'] is None or o['lag'] >= 1),
                            border_n=sum(o['border'] for o in onsets),
                            border_late=sum(o['border'] and (o['lag'] is None or o['lag'] >= 1) for o in onsets))
    gone = [o for o in offsets if o['back'] is None]
    dips = [o for o in offsets if o['back'] is not None]
    res['h9_offsets'] = dict(n=len(offsets), real_gone_6=len(gone), dips=len(dips),
                             gone_persist=dict(Counter(o['persist'] for o in gone)),
                             gone_persist_ge1=sum(o['persist'] >= 1 for o in gone),
                             gone_persist_ge2=sum(o['persist'] >= 2 for o in gone),
                             dip_persist=dict(Counter(o['persist'] for o in dips)),
                             border_gone=sum(o['border'] for o in gone),
                             border_gone_persist_ge1=sum(o['border'] and o['persist'] >= 1 for o in gone))
    for o in onsets:
        if o['lag'] is None or o['lag'] >= 1:
            moments.append(dict(clip=name, t=o['t'], time_s=o['time_s'], kind='late_accept', sev=1.5 * (7 if o['lag'] is None else o['lag']), detail=o))
    for o in gone:
        if o['persist'] >= 1:
            moments.append(dict(clip=name, t=o['t'] + o['persist'], time_s=F[o['t'] + o['persist']]['time_s'], kind='late_remove',
                                sev=1.5 * o['persist'], detail=o))
    # suppressed H9 arms (no combo arm within 8 px) - any frame
    supp = []
    for t, f in enumerate(F):
        for a, p in enumerate(f['h9']):
            if not present(f['combo'], p):
                supp.append(t)
    res['h9_arms_without_combo_arm'] = dict(n=len(supp), per100_h9=round(100 * len(supp) / max(1, res['arms']['h9_total']), 2),
                                            frames=len(set(supp)))
    # ---------------------------------------------------------------- D. displacement by the smoother
    rows = []
    for t, f in enumerate(F):
        for i, (p, j, tid, span) in enumerate(zip(f['combo'], f['combo_j'], f['combo_ids'], f['combo_track_span'])):
            ob = resample_n(f['byte_oriented'][j], 100)
            q = p if np.linalg.norm(p[0] - ob[0]) + np.linalg.norm(p[-1] - ob[-1]) <= np.linalg.norm(p[0] - ob[-1]) + np.linalg.norm(p[-1] - ob[0]) else p[::-1]
            dmax = float(np.linalg.norm(q - ob, axis=1).max()); dtip = float(np.linalg.norm(q[-1] - ob[-1]))
            # local articulation speed: Chamfer of this byte arm to its own track neighbours carried by ICP
            # segment bounds
            seg = f['seg']; s0 = t; s1 = t
            while s0 > 0 and contig[s0 - 1]: s0 -= 1
            while s1 < n - 1 and contig[s1]: s1 += 1
            rows.append(dict(t=t, dmax=dmax, dtip=dtip, src_scale=f['crop']['side'] / 512.0,
                             d_tr_start=t - span[0], d_tr_end=span[1] - t, tr_len=span[1] - span[0] + 1,
                             d_seg=min(t - s0, s1 - t), tid=tid, i=i))
    dm = np.array([r['dmax'] for r in rows]); dtp = np.array([r['dtip'] for r in rows])
    edge = np.array([min(r['d_tr_start'], r['d_tr_end']) for r in rows]); dseg = np.array([r['d_seg'] for r in rows])
    tl = np.array([r['tr_len'] for r in rows])
    res['smoother_disp_crop_px'] = dict(
        n=len(rows), median_max=round(float(np.median(dm)), 2), p99_max=round(float(np.percentile(dm, 99)), 2), max=round(float(dm.max()), 2),
        gt4=int((dm > 4).sum()), gt8=int((dm > 8).sum()), tip_median=round(float(np.median(dtp)), 2), tip_p99=round(float(np.percentile(dtp, 99)), 2),
        by_track_edge={str(b): [int(((edge == b) if b < 3 else (edge >= 3)).sum()),
                                round(float(np.median(dm[(edge == b) if b < 3 else (edge >= 3)])), 2) if ((edge == b) if b < 3 else (edge >= 3)).any() else None,
                                round(float(np.percentile(dm[(edge == b) if b < 3 else (edge >= 3)], 99)), 2) if ((edge == b) if b < 3 else (edge >= 3)).any() else None]
                       for b in (0, 1, 2, 3)},
        by_seg_edge={str(b): [int(((dseg == b) if b < 6 else (dseg >= 6)).sum()),
                              round(float(np.median(dm[(dseg == b) if b < 6 else (dseg >= 6)])), 2),
                              round(float(np.percentile(dm[(dseg == b) if b < 6 else (dseg >= 6)], 99)), 2)] for b in (0, 1, 2, 3, 6)},
        singleton_tracks=int((tl == 1).sum()), singleton_moved_gt05=int(((tl == 1) & (dm > 0.5)).sum()))
    # per-frame worst displacement + frame rigid rotation for fast-motion relation
    rot = [0.0] + [abs(float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))) for M in rec['Ts']]
    rot = np.array(rot[:n])
    fw = defaultdict(float)
    for r in rows:
        fw[r['t']] = max(fw[r['t']], r['dmax'])
    fwa = np.array([fw.get(t, 0) for t in range(n)])
    hi = rot >= np.percentile(rot, 90)
    res['smoother_disp_vs_rotation'] = dict(rot_p90_deg=round(float(np.percentile(rot, 90)), 2),
                                            frame_worst_median_fast=round(float(np.median(fwa[hi])), 2),
                                            frame_worst_median_rest=round(float(np.median(fwa[~hi])), 2),
                                            frame_worst_p95_fast=round(float(np.percentile(fwa[hi], 95)), 2),
                                            frame_worst_p95_rest=round(float(np.percentile(fwa[~hi], 95)), 2))
    for r in sorted(rows, key=lambda r: -r['dmax'])[:15]:
        moments.append(dict(clip=name, t=r['t'], time_s=F[r['t']]['time_s'], kind='smoother_disp', sev=r['dmax'] / 2,
                            detail={k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}))
    # ---------------------------------------------------------------- E. around detection gaps
    gaps = [t for t in range(n - 1) if not contig[t]]
    gl = []
    for g in gaps:
        w = range(max(0, g - 3), min(n, g + 5))
        gl.append(dict(gap_after_t=g, time_s=F[g]['time_s'], counts_h9=[len(F[t]['h9']) for t in w],
                       counts_combo=[len(F[t]['combo']) for t in w],
                       worst_disp=[round(fw.get(t, 0), 2) for t in w]))
    res['gaps'] = gl
    # ---------------------------------------------------------------- clip start / end
    res['clip_ends'] = dict(first3_counts=[(len(F[t]['h9']), len(F[t]['combo'])) for t in range(3)],
                            last3_counts=[(len(F[t]['h9']), len(F[t]['combo'])) for t in range(n - 3, n)],
                            first3_worst_disp=[round(fw.get(t, 0), 2) for t in range(3)],
                            last3_worst_disp=[round(fw.get(t, 0), 2) for t in range(n - 3, n)])
    return res, moments


def main():
    out, allm = {}, []
    for c in CLIPS:
        r, m = analyze(c)
        out[c] = r; allm += m
        print(c, json.dumps(r, default=str)[:3000], flush=True)
    json.dump(out, open(HERE / 'analysis.json', 'w'), indent=1, default=str)
    json.dump(allm, open(HERE / 'moments.json', 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
