"""Two supporting measurements -> results/extra_<model>.json
1. Score jitter on the clips: every proposal with score >= 0.1 at t is matched to the t+1 proposal with the smallest
   symmetric Chamfer after the linker's rigid transform (accepted <= 4 crop px; same seed type). Reports the density of
   proposals near tau, |delta score| by score bin, and the per-transition probability that a matched pair crosses tau.
2. Val precision by score bin (what the near-threshold curves ARE): curves >= tau = the model's output, TP as in the paper
   matcher at 8 px; curves in [0.10, tau) surviving NMS = would-be additions, TP if within 8 px of a GT arm the output
   missed (marginal value of lowering tau, competition among additions ignored) -> TP rate per score bin, split by
   whether the curve lies within 15 crop px (containment) of a higher-scoring kept curve ('near_twin') or not.
"""
import argparse, json
from multiprocessing import Pool
import numpy as np
from clipdata import Clip, OUT
from diag_predictor import nms_keep
from link import transition, chamfer
from sweep import val_pairs

BINS = [0, 0.1, 0.2, 0.25, 0.31, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0001]


def pair_scores(args):
    C_src_t, C_src_t1, sc_t, sc_t1, R, tt, side, pt_t, pt_t1 = args
    out = []
    s = side / 512.0
    for k, A in C_src_t.items():
        Am = A @ R.T + tt
        best, bk = 1e9, -1
        for q, B in C_src_t1.items():
            if pt_t1[q] != pt_t[k]:
                continue
            c = chamfer(Am, B)
            if c < best:
                best, bk = c, q
        if bk >= 0 and best / s <= 4.0:
            out.append((float(sc_t[k]), float(sc_t1[bk])))
        else:
            out.append((float(sc_t[k]), np.nan))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', default='h9'); a = ap.parse_args()
    res = {}
    with Pool(24) as pool:
        for clip in ['flip_i2', 'sleepy_t04A']:
            C = Clip(a.model, clip); tau = C.tau
            idx, arms = C.arms(C.z['keep'])
            recs = pool.map(transition, [(arms[t], arms[t + 1], C.side(t)) for t in C.trans], chunksize=4)
            sel = lambda f, lo: {int(k): C.src(f, k) for k in np.flatnonzero(C.z['score'][f] >= lo)}
            args = [(sel(t, 0.1), sel(t + 1, 0.02), C.z['score'][t], C.z['score'][t + 1], r['R'], r['t'], C.side(t),
                     C.z['ptype'][t], C.z['ptype'][t + 1]) for r, t in zip(recs, C.trans)]
            P = np.array([p for x in pool.map(pair_scores, args, chunksize=4) for p in x])
            s0, s1 = P[:, 0], P[:, 1]; ok = np.isfinite(s1)
            d = np.abs(s1 - s0)
            per_bin = []
            for lo, hi in zip(BINS[:-1], BINS[1:]):
                m = (s0 >= lo) & (s0 < hi)
                per_bin.append({'bin': [lo, round(min(hi, 1), 2)], 'n': int(m.sum()), 'matched_frac': round(float(ok[m].mean()), 3) if m.any() else None,
                                'abs_dscore_median': round(float(np.median(d[m & ok])), 3) if (m & ok).any() else None,
                                'abs_dscore_p90': round(float(np.percentile(d[m & ok], 90)), 3) if (m & ok).any() else None,
                                'cross_tau_frac': round(float(((s0[m & ok] >= tau) != (s1[m & ok] >= tau)).mean()), 3) if (m & ok).any() else None})
            nT = len(C.trans)
            res[clip] = {'tau': tau, 'proposals_per_frame_within_0.1_of_tau': round(float(((np.abs(C.z['score'] - tau) <= 0.1)).sum(1).mean()), 3),
                         'proposals_per_frame_in_[tau-0.1,tau)': round(float(((C.z['score'] >= tau - 0.1) & (C.z['score'] < tau)).sum(1).mean()), 3),
                         'matched_pairs_crossing_tau_per_transition': round(float(((s0[ok] >= tau) != (s1[ok] >= tau)).sum() / nT), 3),
                         'kept_with_no_match_at_t1_per_transition': round(float(((s0 >= tau) & ~ok).sum() / nT), 3),
                         'abs_dscore_median_all_matched_ge_0.1': round(float(np.median(d[ok])), 3),
                         'abs_dscore_median_near_tau': round(float(np.median(d[ok & (np.abs(s0 - tau) <= 0.1)])), 3),
                         'per_bin': per_bin}
            print(clip, {k: v for k, v in res[clip].items() if k != 'per_bin'}, flush=True)
    # val precision by score bin
    z, pairs = val_pairs(a.model)
    tau0, r0 = float(z['tau']), float(z['nms'])
    rows = []
    for n, M in enumerate(pairs):
        k0, _ = nms_keep(z['score'][n], z['nms_m'][n], tau0, r0, 'sym')        # the model's own output
        keep, _ = nms_keep(z['score'][n], z['nms_m'][n], 0.10, r0, 'sym')      # + the sub-threshold candidates
        dec = np.flatnonzero(k0); mm = z['nms_m'][n]
        tp = {}; ug = set()
        if len(dec) and M.shape[1]:
            sub = M[dec]; ii, jj = np.unravel_index(np.argsort(sub, axis=None, kind='stable'), sub.shape)
            ud = set()
            for c, i, j in zip(sub[ii, jj], ii, jj):
                if c > 8:
                    break
                if i in ud or j in ug:
                    continue
                ud.add(i); ug.add(j); tp[int(dec[i])] = True
        free = [j for j in range(M.shape[1]) if j not in ug]
        for k in np.flatnonzero(keep):
            if k0[k]:
                t_ = tp.get(int(k), False)          # TP of the default output
            else:
                t_ = bool(free) and float(M[k, free].min()) <= 8   # would match a GT arm the default output missed
            higher = [q for q in np.flatnonzero(keep) if z['score'][n][q] > z['score'][n][k]]
            cont = min([min(mm[k, q], mm[q, k]) for q in higher], default=1e9)
            rows.append((float(z['score'][n][k]), bool(t_), cont <= 15.0))
    R = np.array(rows, dtype=float)
    vb = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (R[:, 0] >= max(lo, 0.10)) & (R[:, 0] < hi)
        if not m.any():
            continue
        e = {'bin': [lo, round(min(hi, 1), 2)], 'n': int(m.sum()), 'tp_rate': round(float(R[m, 1].mean()), 3)}
        for name, w in (('near_twin', R[:, 2] == 1), ('isolated', R[:, 2] == 0)):
            mw = m & w
            e[f'{name}_n'] = int(mw.sum()); e[f'{name}_tp_rate'] = round(float(R[mw, 1].mean()), 3) if mw.any() else None
        vb.append(e)
    res['val_precision_by_score'] = {'note': '>= tau: TP of the default output; < tau: would match a GT arm the default output missed', 'bins': vb}
    for e in vb:
        print(e)
    json.dump(res, open(OUT / 'results' / f'extra_{a.model}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
