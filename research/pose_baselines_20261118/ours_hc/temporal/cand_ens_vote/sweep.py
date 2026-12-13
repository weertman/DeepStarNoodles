#!/usr/bin/env python3
"""Hyper-parameter sweep of ens_vote (every configuration logged to sweep/sweep.jsonl).

Fold A / fold B: pseudo sequences split by split_group_id (folds.json: groups largest first, greedy to the smaller
fold), so no source crop group is in both folds. Selection uses fold A only (accuracy) + fold-A pseudo stability + the two approved clips;
fold B and the four extra clips are reported but never used for selection.

Per config: pseudo eval_seq (harness evaluate.py, identical arithmetic) on both folds, and harness clip metrics
(ICP linking) on the clips listed in --clips.
python sweep.py [--grid main|geom|...] [--clips flip_i2,sleepy_t04A] [--nproc 16]
"""
import argparse, hashlib, itertools, json, os, sys, time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
H = Path('$CAMPAIGN/ours_hc/temporal/harness')
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(H))
os.environ.setdefault('OMP_NUM_THREADS', '1')
import cand  # noqa: E402
import api  # noqa: E402
import evaluate as EV  # noqa: E402

PRE = {}          # (unit, m) -> list of per-frame pre dicts (filled before the pool forks)
UNITS = {}        # unit -> (ctx, frames-lite)
LABELS = {}       # seq -> rows sorted by t


def fold_of(gid):
    return 'A' if int(hashlib.sha1(gid.encode()).hexdigest(), 16) % 2 == 0 else 'B'


def _pre_unit(job):
    name, ctx, frames, m = job
    cand.attach_d4(frames, ctx)
    return name, m, [cand.frame_pre(f, m) for f in frames]


def build_pre(ms, clips, nproc):
    jobs = []
    for sets in (('pseudo',), ('clips',)):
        for name, ctx, fr in api.iter_units('h9', sets, True, clips=clips):
            lite = [dict(uid=f['uid'], t=f['t'], time_s=f['time_s'], crop=f['crop'], polys=f['polys']) for f in fr]
            UNITS[name] = (ctx, lite)
            for m in ms:
                jobs.append((name, ctx, fr, m))
    with Pool(nproc) as pool:
        for name, m, pre in pool.imap_unordered(_pre_unit, jobs, chunksize=1):
            PRE[(name, m)] = pre


def preds_unit(name, cfg):
    pre = PRE[(name, cfg['m'])]
    out = []
    for p in pre:
        zf = cand.fuse(p, cfg['w'], cfg['z_miss'], cfg['add_d4'])
        sel = cand.select(p, zf, cfg['theta'], 5.0)
        out.append(cand.geometry(p, sel, cfg.get('geom', 'h9'), cfg.get('avg_gate', 4.0)))
    return out


def _eval_pseudo(job):
    name, cfg = job
    out = preds_unit(name, cfg)
    return name, EV.eval_seq((LABELS[name], out))


def _trans(args):
    return EV._clip_trans(args)


def summarize(U, names):
    meta = [dict(seq=s) for s in names]
    d = EV.pseudo_summary([U[s] for s in names], meta)
    keys = ('F1@8', 'F1@4', 'P@8', 'R@8', 'count_absdiff', 'events_per100', 'split_per100', 'merge_per100', 'appear_per100',
            'vanish_per100', 'jump_per100', 'det_flicker_per100', 'dup_blink_per100', 'dup_per100', 'err_tip_jitter_mean',
            'count_mae')
    return {k: round(d[k], 4) if d[k] is not None else None for k in keys}


def clip_metrics(name, cfg, pool):
    ctx, lite = UNITS[name]
    out = preds_unit(name, cfg)
    preds = {f['uid']: o for f, o in zip(lite, out)}
    # evaluate.clip_units with our pool for the ICP transitions
    U = EV.clip_units(preds, name, pool)
    d = EV.clip_summary(U, name)
    return {k: round(d[k], 4) for k in ('count_mean', 'count_absdiff', 'events_per100', 'appear_per100', 'vanish_per100',
                                         'split_per100', 'merge_per100', 'jump_per100', 'tip_mean_srcpx')}


def grid(kind):
    if kind == 'main':
        for w, th, zm, ad, m in itertools.product((0.5, 0.65, 0.8), (-0.3, 0.0, 0.3), (-2.0, -4.0), (False, True), (6.0, 8.0)):
            yield dict(w=w, theta=th, z_miss=zm, add_d4=ad, m=m, geom='h9')
    elif kind == 'ref':
        yield dict(w=1.0, theta=0.0, z_miss=-2.0, add_d4=False, m=6.0, geom='h9')        # = raw H9
        yield dict(w=0.0, theta=0.0, z_miss=-50.0, add_d4=True, m=6.0, geom='h9')       # ~ D4 vote only
    else:
        for c in json.loads(kind):
            yield c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grid', default='main'); ap.add_argument('--clips', default='flip_i2,sleepy_t04A')
    ap.add_argument('--nproc', type=int, default=16); ap.add_argument('--out', default='sweep/sweep.jsonl')
    ap.add_argument('--ms', default='6,8')
    a = ap.parse_args()
    clips = a.clips.split(',') if a.clips else []
    rows = [json.loads(l) for l in open(H / 'pseudo' / 'labels.jsonl')]
    for r in rows:
        LABELS.setdefault(r['seq'], []).append(r)
    for s in LABELS:
        LABELS[s].sort(key=lambda r: r['t'])
    fold = json.load(open(HERE / 'folds.json'))['fold']
    regime = {s: v[0]['regime'] for s, v in LABELS.items()}
    t0 = time.time()
    build_pre([float(x) for x in a.ms.split(',')], clips, a.nproc)
    print(f'pre built {time.time() - t0:.0f}s; fold A {sum(v == "A" for v in fold.values())} seqs', flush=True)
    out = HERE / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    seqs = sorted(LABELS)
    with Pool(a.nproc) as pool:
        for cfg in grid(a.grid):
            t1 = time.time()
            U = dict(pool.map(_eval_pseudo, [(s, cfg) for s in seqs], chunksize=2))
            rec = dict(cfg=cfg)
            for tag, sel in (('A', lambda s: fold[s] == 'A'), ('B', lambda s: fold[s] == 'B'),
                             ('A_rest', lambda s: fold[s] == 'A' and regime[s] == 'rest'),
                             ('A_move', lambda s: fold[s] == 'A' and regime[s] == 'move'), ('all', lambda s: True)):
                rec[tag] = summarize(U, [s for s in seqs if sel(s)])
            for c in clips:
                rec[c] = clip_metrics(c, cfg, pool)
            rec['sec'] = round(time.time() - t1, 1)
            with open(out, 'a') as f:
                f.write(json.dumps(rec) + '\n')
            A = rec['A']
            print(json.dumps(cfg), f"A F1 {A['F1@8']:.4f}/{A['F1@4']:.4f} R {A['R@8']:.3f} dn {A['count_absdiff']:.3f} ev {A['events_per100']:.2f}",
                  ' '.join(f"{c[:8]} {rec[c]['count_absdiff']:.3f}/{rec[c]['events_per100']:.1f}" for c in clips), f"{rec['sec']}s", flush=True)


if __name__ == '__main__':
    main()
