#!/usr/bin/env python3
"""Section 4a numbers recomputed from the rerun predictions (runs/combo, runs/byteonly) with harness functions.
Also: displacement measured per track id (same id in byte and combo) besides the min-over-arms version; per-arm
frozen check (an arm whose polyline equals some arm of the previous frame). Writes check4a.json."""
import hashlib, json, os, sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
os.environ['OMP_NUM_THREADS'] = '1'
T = Path('$CAMPAIGN/ours_hc/temporal')
H = T / 'harness'; sys.path.insert(0, str(H))
import evaluate as EV  # noqa
from common import CACHE, available_clips, load_arms, load_ids, resample, chamfer, clip_frames  # noqa
HERE = Path(__file__).resolve().parent
RC, RB = HERE / 'runs/combo', HERE / 'runs/byteonly'


def byteA(g): return int(hashlib.sha1(('foldA' + g).encode()).hexdigest(), 16) % 2 == 0
def smoothA(g): return int(hashlib.sha1(g.encode()).hexdigest()[:8], 16) % 2 == 0


def cell(v): return f"{v['diff']:+.4f} [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}]{'*' if v['sig'] else ''}"


def count_stats(units):
    n_all, at_mode, trans, same_n, ident, arms, frozen_arms = [], 0, 0, 0, 0, 0, 0
    for fr in units:
        n = [len(a) for a in fr]; n_all += n
        mode = Counter(n).most_common(1)[0][0]; at_mode += sum(x == mode for x in n)
        for a, b in zip(fr[:-1], fr[1:]):
            trans += 1; same_n += int(len(a) == len(b))
            ident += int(len(a) == len(b) and len(a) > 0 and all(np.allclose(np.asarray(x), np.asarray(y), atol=1e-6) for x, y in zip(a, b)))
            for y in b:
                arms += 1
                y = np.asarray(y)
                frozen_arms += int(any(np.asarray(x).shape == y.shape and np.allclose(np.asarray(x), y, atol=1e-6) for x in a))
    return dict(n=round(float(np.mean(n_all)), 3), frac_at_mode=round(at_mode / len(n_all), 3), same_count=round(same_n / trans, 3),
                identical_prev=ident / trans, frozen_arm_frac=frozen_arms / max(1, arms))


def main():
    out = {}
    labels = [json.loads(l) for l in open(H / 'pseudo' / 'labels.jsonl')]
    PC, PB, PH = (json.load(open(p)) for p in (RC / 'preds_pseudo.json', RB / 'preds_pseudo.json', CACHE / 'h9' / 'pseudo_preds.json'))
    U = {}
    for n, p in (('combo', PC), ('byte', PB), ('h9', PH)):
        U[n], meta = EV.pseudo_units(p, labels, 16)
    subs = {'all': lambda m: True, 'rest': lambda m: m['regime'] == 'rest', 'move': lambda m: m['regime'] == 'move',
            'clean': lambda m: not byteA(m['group']) and not smoothA(m['group']),
            'byteA_only': lambda m: byteA(m['group']), 'clean_rest': lambda m: not byteA(m['group']) and not smoothA(m['group']) and m['regime'] == 'rest',
            'clean_move': lambda m: not byteA(m['group']) and not smoothA(m['group']) and m['regime'] == 'move'}
    keys = ['F1@8', 'F1@4', 'R@8', 'count_absdiff', 'events_per100', 'jump_per100', 'split_per100', 'merge_per100',
            'dup_blink_per100', 'err_tip_jitter_mean']
    for sn, f in subs.items():
        k = [i for i, m in enumerate(meta) if f(m)]; mm = [meta[i] for i in k]
        s = lambda V: [V[i] for i in k]
        r = {'n_seq': len(k), 'n_groups': len({m['group'] for m in mm})}
        for a, b in (('combo', 'h9'), ('combo', 'byte'), ('byte', 'h9')):
            c = EV.pseudo_compare(s(U[a]), s(U[b]), mm)
            r[f'{a}-{b}'] = {q: c[q] for q in keys}
            print(f"{sn} n={len(k)} g={r['n_groups']} {a}-{b}: " + '; '.join(f'{q} {cell(c[q])}' for q in keys), flush=True)
        out[sn] = r
    # arm-count table
    seqs = {}
    for r in labels:
        seqs.setdefault(r['seq'], []).append(r)
    order = {s: [r['uid'] for r in sorted(v, key=lambda r: r['t'])] for s, v in seqs.items()}
    cs = {}
    for n, p in (('combo', PC), ('byte', PB), ('h9', PH)):
        cs[f'pseudo|{n}'] = count_stats([[load_arms(p[u]) for u in us] for us in order.values()])
    # clips
    disp = {}
    with Pool(16) as pool:
        for c in available_clips():
            fr = clip_frames(c); uids = [f['uid'] for f in fr]
            A = json.load(open(RC / 'preds_clips' / f'{c}.json')); B = json.load(open(RB / 'preds_clips' / f'{c}.json'))
            Hh = json.load(open(CACHE / 'h9' / 'clips' / f'{c}.json'))
            for n, p in (('combo', A), ('byte', B), ('h9', Hh)):
                cs[f'{c}|{n}'] = count_stats([[load_arms(p[u]) for u in uids]])
            d_min, d_id, where = [], [], []
            for f in fr:
                u = f['uid']
                a, ia = load_arms(A[u]), load_ids(A[u]); b, ib = load_arms(B[u]), load_ids(B[u])
                ar = [resample(np.asarray(x), 2.0) for x in a]; br = [resample(np.asarray(x), 2.0) for x in b]
                bmap = dict(zip(ib, br)) if ib is not None else {}
                for j, x in enumerate(ar):
                    d_min.append(min(chamfer(x, y) for y in br) if br else np.inf)
                    if ia is not None and ia[j] in bmap:
                        d_id.append(chamfer(x, bmap[ia[j]])); where.append((f['time_s'], d_id[-1]))
                    else:
                        d_id.append(np.nan)
            d_min, d_id = np.array(d_min), np.array(d_id)
            w = max(where, key=lambda z: z[1]) if where else None
            disp[c] = dict(n=len(d_min), min_median=float(np.median(d_min)), min_max=float(d_min.max()), min_gt8=int((d_min > 8).sum()),
                           id_matched=int(np.isfinite(d_id).sum()), id_median=float(np.nanmedian(d_id)), id_p99=float(np.nanpercentile(d_id, 99)),
                           id_max=float(np.nanmax(d_id)), id_gt8=int((d_id > 8).sum()), id_gt4=int((d_id > 4).sum()), id_worst_time_s=w[0] if w else None)
            print(c, disp[c], flush=True)
            # byte-only vs h9 clip tip residual (harness clip_compare)
            UB = EV.clip_units(B, c, pool); UH = EV.clip_units(Hh, c, pool)
            cb = EV.clip_compare(UB, UH, c)['tip_mean_srcpx']
            out.setdefault('byte_vs_h9_tip_srcpx', {})[c] = cb
            print(c, 'byte-h9 tip', cell(cb), flush=True)
    for k, v in cs.items():
        print(k, v)
    out['count_stats'] = cs; out['displacement'] = disp
    json.dump(out, open(HERE / 'check4a.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
