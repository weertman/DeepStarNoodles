#!/usr/bin/env python3
"""Statistics checks on the rerun combination vs H9 (and vs byte-only):
 1. pairing: harness block_boot (paired) vs the same with independent resampling of method and ref (unpaired);
 2. own re-implementation of the paired cluster/block bootstrap (different RNG) -> CI agreement;
 3. clip block-length sensitivity (blocks of 10 / 20 / 40 / 60 transitions) and a paired sign-flip permutation test over
    blocks (exact when 2^nB <= 65536) for the 14 harness votes + clip tip residual;
 4. pseudo cluster sign-flip permutation for F1@8 / F1@4 / |dn| / events / tip jitter.
Writes stats.json here.  python -B stats.py RUNDIR
"""
import itertools, json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
os.environ['OMP_NUM_THREADS'] = '1'
T = Path('$CAMPAIGN/ours_hc/temporal')
H = T / 'harness'; sys.path.insert(0, str(H))
import evaluate as EV  # noqa
from common import CACHE, available_clips, clip_cfg, block_boot  # noqa
HERE = Path(__file__).resolve().parent


def ratio_diff(W, S):
    with np.errstate(invalid='ignore', divide='ignore'):
        return (W @ S[0]) / (W @ S[1]) - (W @ S[2]) / (W @ S[3])


def sums(x, blk):
    ub, bi = np.unique(blk, return_inverse=True)
    return [np.bincount(bi, np.asarray(v, float), len(ub)) for v in x], len(ub)


def own_boot(x, blk, nboot=4000, seed=7):
    S, nB = sums(x, blk); rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, nB, nB), minlength=nB) for _ in range(nboot)]).astype(float)
    d = ratio_diff(W, S); d = d[np.isfinite(d)]
    return [float(v) for v in np.percentile(d, [2.5, 97.5])]


def unpaired_boot(x, blk, nboot=4000, seed=7):
    S, nB = sums(x, blk); rng = np.random.default_rng(seed)
    W1 = np.stack([np.bincount(rng.integers(0, nB, nB), minlength=nB) for _ in range(nboot)]).astype(float)
    W2 = np.stack([np.bincount(rng.integers(0, nB, nB), minlength=nB) for _ in range(nboot)]).astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        d = (W1 @ S[0]) / (W1 @ S[1]) - (W2 @ S[2]) / (W2 @ S[3])
    d = d[np.isfinite(d)]
    return [float(v) for v in np.percentile(d, [2.5, 97.5])]


def perm_p(x, blk, nmax=20000, seed=7):
    """Paired sign-flip (swap method/ref within a block) permutation p, two-sided, on the ratio difference."""
    S, nB = sums(x, blk)
    obs = S[0].sum() / S[1].sum() - S[2].sum() / S[3].sum()
    if 2 ** nB <= 65536:
        F = np.array(list(itertools.product([0, 1], repeat=nB)), float)
    else:
        F = np.random.default_rng(seed).integers(0, 2, (nmax, nB)).astype(float)
    a_num = F @ S[2] + (1 - F) @ S[0]; a_den = F @ S[3] + (1 - F) @ S[1]
    b_num = F @ S[0] + (1 - F) @ S[2]; b_den = F @ S[1] + (1 - F) @ S[3]
    with np.errstate(invalid='ignore', divide='ignore'):
        d = a_num / a_den - b_num / b_den
    return float(np.mean(np.abs(d) >= abs(obs) - 1e-12)), float(obs), nB


def main():
    rd = Path(sys.argv[1]); out = {}
    labels = [json.loads(l) for l in open(H / 'pseudo' / 'labels.jsonl')]
    U, meta = EV.pseudo_units(json.load(open(rd / 'preds_pseudo.json')), labels, 16)
    R, _ = EV.pseudo_units(json.load(open(CACHE / 'h9' / 'pseudo_preds.json')), labels, 16)
    grp = np.array([m['group'] for m in meta])
    ps = {}
    for name, (nk, dk, sc) in EV.PSEUDO_CMP.items():
        x = [np.array([EV._unit_vec(u, k) for u in V], float) for V in (U, R) for k in (nk, dk)]
        x[0] *= sc; x[2] *= sc
        b = block_boot(x[0], x[1], x[2], x[3], grp)
        p, obs, nB = perm_p(x, grp)
        ps[name] = dict(diff=b['diff'], harness_ci=b['ci95'], own_ci=own_boot(x, grp), unpaired_ci=unpaired_boot(x, grp),
                        perm_p=p, n_clusters=nB)
    out['pseudo_vs_h9'] = ps
    out['clips'] = {}
    with Pool(16) as pool:
        for c in available_clips():
            A = EV.clip_units(json.load(open(rd / 'preds_clips' / f'{c}.json')), c, pool)
            B = EV.clip_units(json.load(open(CACHE / 'h9' / 'clips' / f'{c}.json')), c, pool)
            assert (A['trans'] == B['trans']).all()
            d = {}
            for name in ('count_absdiff', 'events_per100', 'tip_mean_srcpx', 'split_per100', 'merge_per100', 'jump_per100'):
                nk, dk, sc = EV.CLIP_CMP[name]
                one = np.ones(len(A['trans']))
                x = [sc * A[nk], A[dk] if dk else one, sc * B[nk], B[dk] if dk else one]
                row = {}
                for bl in (10, 20, 40, 60):
                    blk = A['trans'] // bl
                    b = block_boot(*x, blk)
                    p, obs, nB = perm_p(x, blk)
                    row[f'b{bl}'] = dict(diff=round(b['diff'], 4), ci=[round(v, 4) for v in b['ci95']], sig=b['sig'],
                                         perm_p=round(p, 4), nB=nB)
                blk = A['trans'] // clip_cfg(c)['block']
                row['unpaired_ci_default'] = unpaired_boot(x, blk)
                row['own_ci_default'] = own_boot(x, blk)
                d[name] = row
            out['clips'][c] = d
            print(c, 'done', flush=True)
    json.dump(out, open(HERE / f'stats_{rd.name}.json', 'w'), indent=1, default=float)
    for k, v in ps.items():
        print(f"pseudo {k}: diff {v['diff']:+.4f} harness {np.round(v['harness_ci'],4)} own {np.round(v['own_ci'],4)} unpaired {np.round(v['unpaired_ci'],4)} perm_p {v['perm_p']:.4f}")
    for c, d in out['clips'].items():
        for k, r in d.items():
            print(c, k, ' | '.join(f"{b}: {r[b]['diff']:+.3f} {r[b]['ci']}{'*' if r[b]['sig'] else ''} p={r[b]['perm_p']} nB={r[b]['nB']}" for b in ('b10', 'b20', 'b40', 'b60')),
                  '| unpaired', np.round(r['unpaired_ci_default'], 3))


if __name__ == '__main__':
    main()
