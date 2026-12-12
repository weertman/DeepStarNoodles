"""Final evaluation of a chosen configuration:
  1. write harness-format predictions to results/NAME/ (preds_pseudo.json, preds_clips/<clip>.json; + preds_full.json with
     gap-fill flags) and run the harness evaluate.py (unchanged) with --out results/NAME/metrics.json;
  2. extra clip jitter metrics vs raw H9 (residual tip/base median+p90, dlen p90, tip 2nd-difference acceleration) with
     block-bootstrap CIs; flip jump events; sleepy/flip improvement ratio;
  3. pseudo precision of gap-filled arms (paper matcher @8/@4 on the full frame, credited per filled arm);
  4. RTS forward vs time-reversed agreement (offline modes only) on all clips + the pseudo sequences.
python final.py NAME 'CFG_JSON'"""
import json, pickle, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import runlib  # noqa: E402
from runlib import HERE, HARNESS, CACHE, E, dump_preds, available_clips, load_arms  # noqa: E402
import cand  # noqa: E402
from common import match_arms, chamfer, resample  # noqa: E402
import api  # noqa: E402

PY = '$PY'


def _rev_job(args):
    name, ctx, frames, cfg = args
    fr = frames[::-1]
    T = len(fr)
    t_last = fr[0]['time_s']
    fr = [dict(f, time_s=t_last - f['time_s']) for f in fr]
    P = cand.prep(fr, dict(ctx, name=ctx['name'] + '_rev'), break_jump=cfg.get('break_jump', True))
    out, _ = cand.smooth_unit(P, cfg)
    return ctx['kind'], name, {f['uid']: o for f, o in zip(fr, out)}


def agreement(A, B):
    """Per frame: count difference and mean symmetric Chamfer of Hungarian-matched arms (crop px)."""
    from scipy.optimize import linear_sum_assignment
    dn, ch = [], []
    for u in A:
        a = [resample(np.asarray(p), 2.0) for p in A[u]['arms']]; b = [resample(np.asarray(p), 2.0) for p in B[u]['arms']]
        dn.append(abs(len(a) - len(b)))
        if a and b:
            C = np.array([[chamfer(x, y) for y in b] for x in a]); r, c = linear_sum_assignment(C)
            ch += [C[i, j] for i, j in zip(r, c) if C[i, j] < 16]
    return dict(count_absdiff=float(np.mean(dn)), chamfer_mean=float(np.mean(ch)), chamfer_p90=float(np.percentile(ch, 90)))


def main():
    name, cfg = sys.argv[1], json.loads(sys.argv[2])
    do_rev = len(sys.argv) <= 3 or sys.argv[3] != 'norev'
    out = HERE / 'results' / name; out.mkdir(parents=True, exist_ok=True)
    idx = pickle.load(open(HERE / 'cache' / f"prep_index_bj{int(cfg.get('break_jump', True))}.pkl", 'rb'))
    rep = dict(name=name, cfg=cfg)
    t0 = time.time()
    with Pool(24) as pool:
        ps, cl, st = runlib.run_cfg(cfg, idx, pool)
        rep['stats'] = st; rep['smooth_wall_s'] = round(time.time() - t0, 1)
        nf = sum(len(v['arms']) for v in ps.values()) + sum(len(v['arms']) for c in cl.values() for v in c.values())
        rep['arm_frames_out'] = nf
        dump_preds({u: {'arms': v['arms'], 'ids': v['ids']} for u, v in ps.items()}, out / 'preds_pseudo.json')
        for c, p in cl.items():
            dump_preds({u: {'arms': v['arms'], 'ids': v['ids']} for u, v in p.items()}, out / 'preds_clips' / f'{c}.json')
        full = {c: {u: dict(arms=[np.round(a, 2).tolist() for a in v['arms']], ids=[int(i) for i in v['ids']], filled=v['filled'])
                    for u, v in p.items()} for c, p in cl.items()}
        json.dump(full, open(out / 'preds_full.json', 'w'))
        # 1. harness
        r = subprocess.run([PY, str(HARNESS / 'evaluate.py'), '--method', name, '--preds_pseudo', str(out / 'preds_pseudo.json'),
                            '--preds_clips', str(out / 'preds_clips'), '--ref', 'h9', '--out', str(out / 'metrics.json'), '--nproc', '24'],
                           capture_output=True, text=True, cwd=str(HARNESS))
        rep['harness_summary'] = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-2000:]
        print(rep['harness_summary'], flush=True)
        # 2. extra clip metrics
        rep['clips_extra'] = {}
        for c in available_clips():
            X = runlib.clip_extra(cl[c], c, pool)
            Y = runlib.clip_extra(json.load(open(CACHE / 'h9' / 'clips' / f'{c}.json')), c, pool)
            rep['clips_extra'][c] = dict(method=runlib.extra_summary(X), h9=runlib.extra_summary(Y), vs_h9=runlib.extra_compare(X, Y))
        # 3. gap-filled arms on pseudo
        L = runlib.labels()
        g = dict(n=0, tp8=0, tp4=0, rest_n=0, rest_tp8=0, move_n=0, move_tp8=0)
        for s, rows in L.items():
            for r_ in rows:
                v = ps[r_['uid']]
                if not any(v['filled']):
                    continue
                G = [np.asarray(a) for a in r_['arms_gt']]
                for tol in (8, 4):
                    m = match_arms([np.asarray(a) for a in v['arms']], G, float(tol))
                    mp = {i for i, _, _ in m['matches']}
                    for k, fl in enumerate(v['filled']):
                        if fl:
                            if tol == 8:
                                g['n'] += 1; g[f"{r_['regime']}_n"] += 1
                                g['tp8'] += int(k in mp); g[f"{r_['regime']}_tp8"] += int(k in mp)
                            else:
                                g['tp4'] += int(k in mp)
        g['prec8'] = g['tp8'] / g['n'] if g['n'] else None; g['prec4'] = g['tp4'] / g['n'] if g['n'] else None
        rep['pseudo_gapfill'] = g
        # 4. forward vs reversed (offline modes)
        if do_rev and cfg.get('mode', 'rts') != 'oneeuro':
            units = list(api.iter_units('h9', ('pseudo', 'clips'), internals=True))
            res = pool.map(_rev_job, [(n, c, f, cfg) for n, c, f in units], chunksize=1)
            revp = {}; revc = {}
            for kind, n, p in res:
                (revp.update(p) if kind == 'pseudo' else revc.__setitem__(n, p))
            rep['reverse_agreement'] = {'pseudo': agreement(ps, revp), **{c: agreement(cl[c], revc[c]) for c in revc}}
            raw = {}
            # reference: how much reversing changes RAW H9 linking (no smoothing): count only, arms identical by construction
    json.dump(rep, open(out / 'final_report.json', 'w'), indent=1, default=float)
    print(json.dumps({c: {k: (round(v['diff'], 3), [round(x, 3) for x in v['ci95']]) for k, v in d['vs_h9'].items()}
                      for c, d in rep['clips_extra'].items()}))
    print('gapfill', rep['pseudo_gapfill']); print('rev', rep.get('reverse_agreement'))


if __name__ == '__main__':
    main()
