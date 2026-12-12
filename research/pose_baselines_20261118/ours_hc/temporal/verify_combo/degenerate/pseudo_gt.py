#!/usr/bin/env python3
"""GT checks of the smoother's displacement on the pseudo-video (val-derived, scoring only; nothing tuned).
For every combo arm whose pre-smoothing byte_hyst arm lies within 8 px (Chamfer) of a GT arm, compare the error to that
GT arm before (byte) and after (combo) smoothing: symmetric Chamfer and tip error (nearest GT endpoint), crop px.
Variants on the 'move' sequences: temporal stride 1/2/3 (faster motion), and stride 1 with a 1- or 2-frame detection gap
cut out at frames 15(-16) (time_s kept, so both components see a gap). Also 'rest' sequences, stride 1.
Error change is reported by position: distance (frames) to the nearest sequence/segment end.
"""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

os.environ.setdefault('OMP_NUM_THREADS', '1')
T = Path('$CAMPAIGN/ours_hc/temporal')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(T / 'harness')); sys.path.insert(0, str(HERE))
import api  # noqa: E402
from run_combo import run_unit  # noqa: E402
from analyze import ch, resample_n  # noqa: E402

LAB = {}
for l in open(T / 'harness' / 'pseudo' / 'labels.jsonl'):
    r = json.loads(l); LAB[r['uid']] = r


def job(args):
    name, ctx, frames, variant = args
    if variant.startswith('s'):
        st = int(variant[1]); fr = frames[::st]; c = dict(ctx, dt=ctx['dt'] * st, name=f'{name}_{variant}')
    else:   # gap1 / gap2
        g = int(variant[3]); cut = set(range(15, 15 + g))
        fr = [f for f in frames if f['t'] not in cut]; c = dict(ctx, name=f'{name}_{variant}')
    _, rec = run_unit((c['name'], c, fr))
    times = np.array([f['time_s'] for f in rec['frames']]); n = len(times)
    contig = rec['contig']
    rows = []
    for t, f in enumerate(rec['frames']):
        s0 = t; s1 = t
        while s0 > 0 and contig[s0 - 1]: s0 -= 1
        while s1 < n - 1 and contig[s1]: s1 += 1
        dedge = min(t - s0, s1 - t)
        gts = [np.asarray(x, np.float64) for x in LAB[f['uid']]['arms_gt']]
        if not gts:
            continue
        for p, j in zip(f['combo'], f['combo_j']):
            ob = resample_n(f['byte_oriented'][j], 100)
            d = [ch(ob, gq) for gq in gts]; k = int(np.argmin(d))
            if d[k] > 8.0:
                continue
            gq = gts[k]
            q = p if np.linalg.norm(p[0] - ob[0]) <= np.linalg.norm(p[0] - ob[-1]) else p[::-1]
            # tip = byte arm's tip end; GT tip = GT endpoint nearest to it
            ge = gq[[0, -1]]; gi = int(np.argmin(np.linalg.norm(ge - ob[-1], axis=1)))
            tb = float(np.linalg.norm(ob[-1] - ge[gi])); tc = float(np.linalg.norm(q[-1] - ge[gi]))
            rows.append((dedge, d[k], ch(q, gq), tb, tc, float(np.linalg.norm(q - ob, axis=1).max())))
    return variant, LAB[frames[0]['uid']]['regime'], LAB[frames[0]['uid']]['split_group_id'], rows


def summ(R):
    A = np.array(R)
    dch = A[:, 2] - A[:, 1]; dtip = A[:, 4] - A[:, 3]
    out = dict(n=len(A), chamfer_byte=round(float(A[:, 1].mean()), 3), chamfer_combo=round(float(A[:, 2].mean()), 3),
               tip_byte=round(float(A[:, 3].mean()), 3), tip_combo=round(float(A[:, 4].mean()), 3),
               frac_tip_worse_gt2=round(float((dtip > 2).mean()), 4), frac_tip_better_gt2=round(float((dtip < -2).mean()), 4),
               frac_tip_worse_gt4=round(float((dtip > 4).mean()), 4), worst_tip_increase=round(float(dtip.max()), 2),
               disp_gt8=int((A[:, 5] > 8).sum()), disp_gt8_tip_worse=int(((A[:, 5] > 8) & (dtip > 0)).sum()))
    for b in (0, 1, 2):
        m = A[:, 0] == b
        if m.any():
            out[f'edge{b}_tip_byte_combo'] = [int(m.sum()), round(float(A[m, 3].mean()), 3), round(float(A[m, 4].mean()), 3)]
    m = A[:, 0] >= 3
    out['interior_tip_byte_combo'] = [int(m.sum()), round(float(A[m, 3].mean()), 3), round(float(A[m, 4].mean()), 3)]
    return out


def main():
    units = list(api.iter_units('h9', ('pseudo',), True, 'pseudo', None))
    jobs = []
    for n_, ctx, fr in units:
        reg = LAB[fr[0]['uid']]['regime']
        vs = ['s1', 's2', 's3', 'gap1', 'gap2'] if reg == 'move' else ['s1', 'gap2']
        jobs += [(n_, ctx, fr, v) for v in vs]
    with Pool(12) as p:
        res = p.map(job, jobs, chunksize=1)
    out = {}
    for reg in ('move', 'rest'):
        for v in ('s1', 's2', 's3', 'gap1', 'gap2'):
            R = [r for vv, rg, _, rows in res if vv == v and rg == reg for r in rows]
            if R:
                out[f'{reg}|{v}'] = summ(R)
                print(reg, v, out[f'{reg}|{v}'], flush=True)
    json.dump(out, open(HERE / 'pseudo_gt.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
