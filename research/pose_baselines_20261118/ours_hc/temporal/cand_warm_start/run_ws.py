#!/usr/bin/env python3
"""Run warm-start configs over the pseudo-video (16 sequences per batch, frame t of each) and the 6 clips (one batch,
each clip one causal sequence); one shared dense forward per frame batch serves every config.

python run_ws.py --cfgs '[{"motion":"icp","delta":0.02,"kappa":0}, ...]' [--sets pseudo,clips] [--device cuda:0] [--tag X]
-> runs/<cfg.name>/{preds_pseudo.json, preds_clips/<clip>.json, meta.json, int_<clip>.npz (approved clips), run.json}
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ws_predictor import WSPredictor, Cfg, HARN  # noqa: E402
sys.path.insert(0, str(HARN))
import api                                          # noqa: E402
from common import dump_preds                       # noqa: E402

APPROVED = ('flip_i2', 'sleepy_t04A')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfgs', required=True); ap.add_argument('--sets', default='pseudo,clips')
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--out', default=str(HERE / 'runs')); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--pad', type=int, default=16, help='fixed batch size of the dense + plain pass (16 = harness cache)')
    a = ap.parse_args()
    cfgs = [Cfg(**c) for c in json.loads(a.cfgs)]
    logf = open(HERE / 'logs' / f'run_{int(time.time())}.log', 'a')
    def log(s):
        print(s, flush=True); logf.write(s + '\n'); logf.flush()
    log(f'cfgs {[c.name for c in cfgs]}')
    P = WSPredictor(a.device)
    res = {c.name: {} for c in cfgs}
    t0 = time.time(); nfr = 0
    sets = a.sets.split(',')
    if 'pseudo' in sets:
        units = list(api.iter_units('h9', ('pseudo',)))
        if a.limit:
            units = units[:a.limit]
        for g in range(0, len(units), a.batch):
            grp = units[g:g + a.batch]
            o = P.run_group([u[2] for u in grp], cfgs, [u[1]['dt'] for u in grp], pad=a.pad)
            for c in cfgs:
                res[c.name].update(o[c.name])
            nfr += sum(len(u[2]) for u in grp)
            log(f'pseudo {g + len(grp)}/{len(units)} seqs  {time.time() - t0:.0f}s  mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB')
        for c in cfgs:
            d = Path(a.out) / c.name; d.mkdir(parents=True, exist_ok=True)
            dump_preds({u: {'arms': list(r['arms']), 'ids': r['ids']} for u, r in res[c.name].items()}, d / 'preds_pseudo.json')
    clip_uids = {}
    if 'clips' in sets:
        units = list(api.iter_units('h9', ('clips',)))
        o = P.run_group([u[2] for u in units], cfgs, [u[1]['dt'] for u in units], log=log, keep_internals=True, pad=a.pad)
        nfr += sum(len(u[2]) for u in units)
        for c in cfgs:
            d = Path(a.out) / c.name
            for name, ctx, frames in units:
                dump_preds({f['uid']: {'arms': list(o[c.name][f['uid']]['arms']), 'ids': o[c.name][f['uid']]['ids']} for f in frames},
                           d / 'preds_clips' / f'{name}.json')
                if name in APPROVED:
                    recs = [o[c.name][f['uid']]['int'] for f in frames]
                    Kp = max(len(r['score']) for r in recs); Fn = len(recs)
                    z = dict(uids=np.array([f['uid'] for f in frames]), tau=P.tau, nms=P.nms,
                             score=np.zeros((Fn, Kp), np.float32), keep=np.zeros((Fn, Kp), bool), valid=np.zeros((Fn, Kp), bool),
                             ctrl=np.full((Fn, Kp, 10, 2), -1e4, np.float32), anc=np.full((Fn, Kp, 2), -1e4, np.float32),
                             ptype=np.zeros((Fn, Kp), np.int8), supp_by=np.full((Fn, Kp), -1, np.int16),
                             nms_m=np.full((Fn, Kp, Kp), 1e4, np.float16), isprior=np.zeros((Fn, Kp), bool))
                    for fi, r in enumerate(recs):
                        k = len(r['score'])
                        r = dict(r); r['score'] = np.where(r['valid'], r['score'], 0.0)
                        for key in ('score', 'keep', 'valid', 'ctrl', 'anc', 'ptype', 'supp_by', 'isprior'):
                            z[key][fi, :k] = r[key]
                        z['nms_m'][fi, :k, :k] = r['nms_m']
                    z['ctrl'][~z['valid']] = -1e4
                    np.savez_compressed(d / f'int_{name}.npz', **z)
                for f in frames:
                    o[c.name][f['uid']].pop('int', None)
            res[c.name].update(o[c.name])
    for c in cfgs:
        d = Path(a.out) / c.name; d.mkdir(parents=True, exist_ok=True)
        meta = {u: dict(src=r['src'], age=r['age'], score=[round(float(s), 4) for s in r['score']], reset=r['reset'], nq=r['nq'],
                        plain_n=r['plain_n']) for u, r in res[c.name].items()}
        prevm = d / 'meta.json'
        if prevm.exists() and sets != ['pseudo', 'clips']:
            old = json.load(open(prevm)); old.update(meta); meta = old
        json.dump(meta, open(prevm, 'w'))
        json.dump(dict(cfg=c.__dict__, sets=sets, frames=nfr, wall_s=round(time.time() - t0, 1),
                       gpu_frames_per_s=round(nfr / (time.time() - t0), 2), n_cfgs_shared=len(cfgs),
                       max_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), pad=a.pad), open(d / ('run.json' if sets == ['pseudo', 'clips'] else f"run_{'_'.join(sets)}.json"), 'w'), indent=1)
    log(f'done {nfr} frames x {len(cfgs)} cfgs in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
