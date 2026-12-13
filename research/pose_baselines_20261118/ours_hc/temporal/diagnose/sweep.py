"""Per-frame keep-threshold / NMS sweep from cached internals: clip stability vs single-frame val F1 (8 and 4 px).

python sweep.py --model h9|d4   -> results/sweep_<model>.json, results/sweep_<model>.txt
Every setting is applied to every frame independently (no temporal information):
  tau     keep threshold on the proposal score
  radius  greedy NMS radius (crop px); 0 = off
  mode    'sym'  built-in: 0.5 (m_ij + m_ji) <= radius  (m = one-sided mean NN distance, 32-pt curves)
          'min'  containment: min(m_ij, m_ji) <= radius (also removes a partial copy lying on a longer curve)
Plus a temporal PREVIEW (not per-frame, flagged 'hyst'): hysteresis keep = NMS survivors among score >= tau_lo whose
score >= tau_hi, or that match (sym Chamfer <= 8 crop px after the linker's rigid transform) an arm kept in the previous
frame. Its val F1 cannot be measured on single frames; it is bounded by the per-frame rows at tau_lo and tau_hi.
Clip stability = the temporal_baseline linker; paired block bootstrap (baseline blocks) of the difference vs the default.
Val F1 = the paper matcher (hc._match: predictions resampled every 2 px, symmetric Chamfer, greedy one-to-one).
"""
import argparse, json, sys
from multiprocessing import Pool
import numpy as np
from scipy.spatial.distance import cdist
from clipdata import Clip, load_val, OUT, ROOT, B100
from diag_predictor import nms_keep
from link import transition, stats, chamfer, KINDS, CLIPS
sys.path.insert(0, str(ROOT / 'core_snapshot'))
from deepstarnoodles.dataset import _resample_polyline   # noqa: E402

SEED, NBOOT = 20261126, 2000


def val_pairs(model):
    z = load_val(model)
    rows = [json.loads(l) for l in open(ROOT / 'data/val.jsonl')]
    assert list(z['uids']) == [r['uid'] for r in rows]
    curves = np.einsum('pm,nkmc->nkpc', B100, z['ctrl'].astype(np.float64))
    out = []
    for n, r in enumerate(rows):
        gt = [np.asarray(g, float) for g in r['arms_gt']]
        M = np.full((curves.shape[1], len(gt)), np.inf)
        for k in range(curves.shape[1]):
            dd = _resample_polyline(curves[n, k], spacing=2.0)
            for j, g in enumerate(gt):
                D = cdist(dd, g); M[k, j] = 0.5 * (D.min(1).mean() + D.min(0).mean())
        out.append(M)
    return z, out


def val_f1(z, pairs, tau, radius, mode, tols=(8, 4)):
    tot = np.zeros((len(tols), 3))
    for n, M in enumerate(pairs):
        keep, _ = nms_keep(z['score'][n], z['nms_m'][n], tau, radius, mode)
        dec = np.flatnonzero(keep); G = M.shape[1]
        if not len(dec) or not G:
            tot += np.array([(0, len(dec), G)] * len(tols)); continue
        sub = M[dec]
        ii, jj = np.unravel_index(np.argsort(sub, axis=None, kind='stable'), sub.shape)   # (c, i, j) order as hc._match
        cs = sub[ii, jj]
        for a, tol in enumerate(tols):
            ud, ug, tp = set(), set(), 0
            for c, i, j in zip(cs, ii, jj):
                if c > tol:
                    break
                if i in ud or j in ug:
                    continue
                ud.add(i); ug.add(j); tp += 1
            tot[a] += (tp, len(dec) - tp, G - tp)
    res = {}
    for a, tol in enumerate(tols):
        tp, fp, fn = tot[a]
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        res[f'f1_{tol}'] = round(2 * p * r / max(p + r, 1e-9), 4); res[f'p_{tol}'] = round(p, 4); res[f'r_{tol}'] = round(r, 4)
    return res


def run_clip(C, pool, keep):
    idx, arms = C.arms(keep)
    recs = pool.map(transition, [(arms[t], arms[t + 1], C.side(t)) for t in C.trans], chunksize=4)
    s, kc = stats(arms, C.trans, recs)
    per = {'dn': np.array([abs(r['nB'] - r['nA']) for r in recs], float),
           'ev': np.array([len(r['events']) for r in recs], float),
           'av': np.array([sum(e['kind'] in ('appear', 'vanish') for e in r['events']) for r in recs], float),
           'sm': np.array([sum(e['kind'] in ('split', 'merge') for e in r['events']) for r in recs], float),
           'armf': np.array([(r['nA'] + r['nB']) / 2 for r in recs])}
    return s, per, recs, idx


def hysteresis(C, recs0, tau_lo, tau_hi, radius, mode, gate_crop=8.0):
    """Temporal preview: per frame, NMS over score >= tau_lo; keep if score >= tau_hi or matched to a kept arm at t-1."""
    F = C.F; keep = np.zeros((F, C.K), bool)
    tpos = {t: i for i, t in enumerate(C.trans)}
    for f in range(F):
        cand, _ = nms_keep(C.z['score'][f], C.z['nms_m'][f], tau_lo, radius, mode)
        hi = cand & (C.z['score'][f] >= tau_hi)
        keep[f] = hi
        if f - 1 in tpos and keep[f - 1].any():
            R, t = recs0[tpos[f - 1]]['R'], recs0[tpos[f - 1]]['t']
            prev = [C.src(f - 1, k) @ R.T + t for k in np.flatnonzero(keep[f - 1])]
            sc = C.side(f - 1) / 512
            for k in np.flatnonzero(cand & ~hi):
                cur = C.src(f, k)
                if min(chamfer(p, cur) for p in prev) <= gate_crop * sc:
                    keep[f, k] = True
    return keep


def boot(per_m, per_r, block, key):
    T = len(per_m['dn']); bidx = np.arange(T) // block; nB = bidx.max() + 1
    rng = np.random.default_rng(SEED)
    W = np.stack([np.bincount(rng.integers(0, nB, nB), minlength=nB) for _ in range(NBOOT)]).astype(float)
    S = lambda x: np.bincount(bidx, x, nB)
    if key == 'dn':
        d = (W @ S(per_m['dn'])) / (W @ S(np.ones(T))) - (W @ S(per_r['dn'])) / (W @ S(np.ones(T)))
    else:
        d = 100 * (W @ S(per_m[key])) / (W @ S(per_m['armf'])) - 100 * (W @ S(per_r[key])) / (W @ S(per_r['armf']))
    return [round(float(x), 3) for x in np.percentile(d, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', default='h9'); a = ap.parse_args()
    clips = {c: Clip(a.model, c) for c in ['flip_i2', 'sleepy_t04A']}
    tau0, r0 = clips['flip_i2'].tau, clips['flip_i2'].nms
    taus = sorted({0.15, 0.2, 0.25, 0.35, 0.4, 0.45, 0.5, 0.6, tau0})
    grid = [(t, r, 'sym') for t in taus for r in (0.0, r0, 8.0, 12.0, 16.0)] + [(t, r, 'min') for t in taus for r in (3.0, 6.0, 10.0)]
    grid = list(dict.fromkeys(grid))
    z, pairs = val_pairs(a.model)
    rows = []
    with Pool(24) as pool:
        ref = {c: run_clip(C, pool, C.keep()) for c, C in clips.items()}
        for (tau, rad, mode) in grid:
            row = {'tau': tau, 'radius': rad, 'mode': mode, 'default': bool(tau == tau0 and rad == r0 and mode == 'sym'),
                   'val': val_f1(z, pairs, tau, rad, mode)}
            for c, C in clips.items():
                s, per, _, _ = run_clip(C, pool, C.keep(tau, rad, mode))
                R = ref[c][1]; blk = CLIPS[c]['block']
                row[c] = {**{k: round(v, 4) for k, v in s.items()},
                          'ci_dn_vs_default': boot(per, R, blk, 'dn'), 'ci_events_vs_default': boot(per, R, blk, 'ev')}
            rows.append(row)
            print(f"tau {tau:.2f} r {rad:4.1f} {mode}  val F1 {row['val']['f1_8']:.4f}/{row['val']['f1_4']:.4f}  "
                  + '  '.join(f"{c[:5]} |dn| {row[c]['count_absdiff']:.3f} ev {row[c]['events_total']} n {row[c]['count_mean']:.2f}" for c in clips), flush=True)
        # temporal preview: hysteresis
        for tlo, thi in [(0.2, tau0), (0.25, tau0), (0.15, tau0), (0.2, 0.4), (0.25, 0.4)]:
            row = {'tau': [tlo, thi], 'radius': r0, 'mode': 'hyst', 'default': False,
                   'val_bounds': {'tau_lo': val_f1(z, pairs, tlo, r0, 'sym'), 'tau_hi': val_f1(z, pairs, thi, r0, 'sym')}}
            for c, C in clips.items():
                keep = hysteresis(C, ref[c][2], tlo, thi, r0, 'sym')
                s, per, _, _ = run_clip(C, pool, keep)
                R = ref[c][1]; blk = CLIPS[c]['block']
                row[c] = {**{k: round(v, 4) for k, v in s.items()},
                          'ci_dn_vs_default': boot(per, R, blk, 'dn'), 'ci_events_vs_default': boot(per, R, blk, 'ev')}
            rows.append(row)
            print(f"HYST lo {tlo} hi {thi}  " + '  '.join(f"{c[:5]} |dn| {row[c]['count_absdiff']:.3f} ev {row[c]['events_total']} n {row[c]['count_mean']:.2f}" for c in clips), flush=True)
    json.dump(rows, open(OUT / 'results' / f'sweep_{a.model}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
