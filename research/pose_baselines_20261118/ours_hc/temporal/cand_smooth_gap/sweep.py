"""Staged sweep. Every configuration is logged to logs/sweep.jsonl (pseudo fold A / fold B / all, per regime, and all
6 clips' |dn|, events/100, residual tip/base jitter). Usage: python sweep.py STAGE [--clips 0|1]"""
import argparse, json, pickle, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import runlib  # noqa: E402
from runlib import HERE  # noqa: E402

LOG = HERE / 'logs' / 'sweep.jsonl'
RTS = dict(mode='rts', W=6, gamma=0, recon='delta', G=0)


def stage_configs(stage):
    if stage == 'repr':
        return [dict(mode='none', recon='delta'), dict(mode='none', recon='direct'), dict(mode='none', recon='direct', K=16)]
    if stage == 'rts1':
        return [dict(RTS, lq_base=b, lq_L=l, lq_theta=t) for b in (-2, -1, 0) for l in (-1, 0, 1) for t in (-1, 0, 1)]
    if stage.startswith('json:'):
        return json.loads(stage[5:])
    raise SystemExit(f'unknown stage {stage}')


def ref_cache(pool):
    p = HERE / 'cache' / 'ref_h9.pkl'
    if p.exists():
        return pickle.load(open(p, 'rb'))
    R, meta = runlib.ref_pseudo(pool)
    RC = {c: runlib.ref_clip_units(c, pool) for c in runlib.available_clips()}
    pickle.dump((R, meta, RC), open(p, 'wb'))
    return R, meta, RC


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('stage'); ap.add_argument('--clips', type=int, default=1)
    ap.add_argument('--tag', default=None); ap.add_argument('--bj', type=int, default=1)
    a = ap.parse_args()
    idx = pickle.load(open(HERE / 'cache' / f'prep_index_bj{a.bj}.pkl', 'rb'))
    with Pool(32) as pool:
        R, meta, RC = ref_cache(pool)
        for cfg in stage_configs(a.stage):
            cfg = dict(cfg, break_jump=bool(a.bj))
            t0 = time.time()
            sets = ('pseudo', 'clip') if a.clips else ('pseudo',)
            ps, cl, st = runlib.run_cfg(cfg, idx, pool, sets=sets)
            t1 = time.time()
            U, m = runlib.pseudo_eval(ps, pool)
            S = runlib.summarise(U, m, R)
            rec = dict(stage=a.tag or a.stage.split(':')[0], cfg=cfg, stats=st, pseudo=S, smooth_s=round(t1 - t0, 1))
            if a.clips:
                rec['clips'] = {}
                for c in runlib.available_clips():
                    d, _ = runlib.clip_eval(cl[c], c, pool, RC[c])
                    rec['clips'][c] = {k: d[k] for k in ('count_absdiff', 'events_per100', 'split_per100', 'merge_per100', 'appear_per100',
                                                         'vanish_per100', 'jump_per100', 'tip_mean_srcpx', 'base_mean_srcpx', 'dlen_mean_srcpx', 'count_mean')}
                    rec['clips'][c]['vs'] = {k: [round(d['vs_ref'][k]['diff'], 4), *[round(x, 4) for x in d['vs_ref'][k]['ci95']]]
                                             for k in ('count_absdiff', 'events_per100', 'tip_mean_srcpx', 'base_mean_srcpx')}
            rec['eval_s'] = round(time.time() - t1, 1)
            with open(LOG, 'a') as fh:
                fh.write(json.dumps(rec, default=float) + '\n')
            A = S['A']; Av = S['A_vs_h9']
            line = (f"{json.dumps({k: v for k, v in cfg.items() if k not in ('break_jump',)})} | A F1@8 {A['F1@8']:.4f} ({Av['F1@8']['diff']:+.4f}) "
                    f"F1@4 {A['F1@4']:.4f} ({Av['F1@4']['diff']:+.4f}) R@8 {A['R@8']:.4f} tipjit {A['err_tip_jitter_mean']:.3f} "
                    f"| all F1@4 {S['all']['F1@4']:.4f} tipjit {S['all']['err_tip_jitter_mean']:.3f} |dn| {S['all']['count_absdiff']:.3f}")
            if a.clips:
                line += ' | ' + ' '.join(f"{c[:8]} {v['tip_mean_srcpx']:.2f}/{v['count_absdiff']:.3f}" for c, v in rec['clips'].items())
            print(line, f"[{rec['smooth_s']}+{rec['eval_s']}s]", flush=True)


if __name__ == '__main__':
    main()
