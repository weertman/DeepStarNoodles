#!/usr/bin/env python3
"""Local runner + staged sweep for byte_hyst (writes only inside cand_byte_hyst/).

Mirrors harness/run_postproc.py (same api.iter_units input, same process() contract) but keeps all outputs here,
precomputes the config-independent ICP motions once per unit, and scores pseudo fold A / fold B separately with the
harness's own evaluate.py functions (imported, unchanged).

Fold A (fixed before any sweep): pseudo sequences whose split_group_id g has int(sha1('foldA'+g)) even
  -> 83 sequences (40 rest / 43 move); fold B = the other 77 (held out from selection).

python sweep.py stage1 | stage2 | one --kw '{...}' --name NAME [--sets pseudo,clips] [--clips all]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse, hashlib, json, pickle, sys, time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
H = HERE.parent / 'harness'
sys.path.insert(0, str(H)); sys.path.insert(0, str(HERE))
import api  # noqa: E402
import evaluate as ev  # noqa: E402
from common import dump_preds, match_arms, load_arms, clip_cfg, CACHE  # noqa: E402
import cand  # noqa: E402

APPROVED = ['flip_i2', 'sleepy_t04A']
ALL_CLIPS = ['flip_i2', 'sleepy_t04A', 'flip_i3_R1W1', 'flip_i9_R3W1', 'sleepy_t04B', 'sleepy_t06C']
NPROC = int(os.environ.get('NPROC', 24))
LABELS = [json.loads(l) for l in open(H / 'pseudo' / 'labels.jsonl')]
SEQ_ROWS = defaultdict(list)
for _r in LABELS:
    SEQ_ROWS[_r['seq']].append(_r)
for _s in SEQ_ROWS:
    SEQ_ROWS[_s].sort(key=lambda r: r['t'])


def fold_of(seq):
    g = SEQ_ROWS[seq][0]['split_group_id']
    return 'A' if int(hashlib.sha1(('foldA' + g).encode()).hexdigest(), 16) % 2 == 0 else 'B'


UNITS = []      # (name, ctx, frames, motions) -- filled before the pool forks


def load_units(clips):
    cache = HERE / 'cache' / 'motions.pkl'
    mots = pickle.load(open(cache, 'rb')) if cache.exists() else {}
    units = list(api.iter_units('h9', ('pseudo',), True)) + list(api.iter_units('h9', ('clips',), True, clips=clips))
    todo = [k for k, (n, _, _) in enumerate(units) if n not in mots]
    if todo:
        with Pool(NPROC) as pool:
            res = pool.map(_motion_job, [units[k][2] for k in todo], chunksize=1)
        for k, m in zip(todo, res):
            mots[units[k][0]] = m
        cache.parent.mkdir(exist_ok=True); pickle.dump(mots, open(cache, 'wb'))
    return [(n, c, f, mots[n]) for n, c, f in units]


def _motion_job(frames):
    return cand.motions(frames, [api.curves(f, 100) for f in frames])


def _proc_job(args):
    k, kw = args
    name, ctx, frames, mot = UNITS[k]
    t0 = time.time()
    out = cand.process(frames, ctx, _motions=mot, **kw)
    return name, out, time.time() - t0


def _eval_seq_job(args):
    """Harness eval_seq + per-arm TP flags (for the low-score-continuation precision)."""
    seq, entries = args
    rows = SEQ_ROWS[seq]
    u = ev.eval_seq((rows, entries))
    low = defaultdict(float)
    for r, e in zip(rows, entries):
        P = load_arms(e); G = [np.asarray(g, np.float64) for g in r['arms_gt']]
        meta = e.get('_meta', []) if isinstance(e, dict) else []
        for tol in (8.0, 4.0):
            tp = {i for i, _, _ in match_arms(P, G, tol)['matches']}
            for i, m in enumerate(meta):
                if m['s'] < 0.31:
                    low[f'n{int(tol)}'] += 1; low[f'tp{int(tol)}'] += int(i in tp)
    u['low'] = dict(low)
    return u


def run(kw, pool, pseudo_seqs, clips, keep_preds=False):
    idx = [k for k, (n, c, _, _) in enumerate(UNITS) if (c['kind'] == 'pseudo' and n in pseudo_seqs) or
           (c['kind'] == 'clip' and n in clips)]
    res = pool.map(_proc_job, [(k, kw) for k in idx], chunksize=1)
    out = {n: (o, dt) for n, o, dt in res}
    return out


_REF = {}


def ref_units(seqs, clips, pool):
    key = 'ref'
    p = HERE / 'cache' / os.environ.get('REF_CACHE', 'ref_units.pkl')
    if not _REF and p.exists():
        _REF.update(pickle.load(open(p, 'rb')))
    need = [s for s in seqs if s not in _REF.get('pseudo', {})]
    if need:
        rp = json.load(open(CACHE / 'h9' / 'pseudo_preds.json'))
        U = pool.map(_eval_seq_job, [(s, [rp[r['uid']] for r in SEQ_ROWS[s]]) for s in need], chunksize=2)
        _REF.setdefault('pseudo', {}).update(dict(zip(need, U)))
    for c in clips:
        if c not in _REF.get('clips', {}):
            _REF.setdefault('clips', {})[c] = ev.clip_units(json.load(open(CACHE / 'h9' / 'clips' / f'{c}.json')), c, pool)
    pickle.dump(_REF, open(p, 'wb'))
    return _REF


def score(out, pool, seqs, clips):
    """Metrics of one run on the given pseudo sequences and clips, with paired CIs vs raw H9."""
    R = ref_units(seqs, clips, pool)
    res = {}
    if seqs:
        U = pool.map(_eval_seq_job, [(s, [out[s][0][t] for t in range(len(SEQ_ROWS[s]))]) for s in seqs], chunksize=2)
        meta = [dict(seq=s, regime=SEQ_ROWS[s][0]['regime'], group=SEQ_ROWS[s][0]['split_group_id'],
                     family=SEQ_ROWS[s][0]['source_family'], stratum=SEQ_ROWS[s][0]['stratum']) for s in seqs]
        lows = [u.pop('low', {}) for u in U]
        Rr = [{k: v for k, v in R['pseudo'][s].items() if k != 'low'} for s in seqs]
        d = {'all': ev.pseudo_summary(U, meta), 'vs_ref': ev.pseudo_compare(U, Rr, meta)}
        for rg in ('rest', 'move'):
            sel = [k for k, m in enumerate(meta) if m['regime'] == rg]
            d[rg] = ev.pseudo_summary([U[k] for k in sel], [meta[k] for k in sel])
            d[f'vs_ref_{rg}'] = ev.pseudo_compare([U[k] for k in sel], [Rr[k] for k in sel], [meta[k] for k in sel])
        low = defaultdict(float)
        for u in lows:
            for k, v in u.items():
                low[k] += v
        d['low'] = {'n_arms': low['n8'], 'frac_of_output': low['n8'] / max(1, sum(u['tp8'] + u['fp8'] for u in U)),
                    'P@8': low['tp8'] / low['n8'] if low['n8'] else None, 'P@4': low['tp4'] / low['n4'] if low['n4'] else None}
        loss = [k for k in ('F1@8', 'F1@4') if d['vs_ref'][k]['diff'] < -0.005 and d['vs_ref'][k]['sig']]
        d['accuracy'] = 'LOSS(' + ','.join(loss) + ')' if loss else 'ok'
        res['pseudo'] = d
    res['clips'] = {}
    for c in clips:
        frames = [f for n, ctx, f, _ in UNITS if n == c][0]
        preds = {f['uid']: o for f, o in zip(frames, out[c][0])}
        Uc = ev.clip_units(preds, c, pool)
        dc = ev.clip_summary(Uc, c); dc['vs_ref'] = ev.clip_compare(Uc, R['clips'][c], c)
        lows = [m for o in out[c][0] for m in o['_meta'] if m['s'] < 0.31]
        dc['low_arms'] = len(lows); dc['low_run_max'] = max([m['low_run'] for m in lows] + [0])
        res['clips'][c] = dc
    lr = [m['low_run'] for n in out for o in out[n][0] for m in o['_meta']]
    res['low_run_max_all'] = max(lr + [0])
    res['proc_s'] = sum(dt for _, dt in out.values()); res['proc_frames'] = sum(len(o) for o, _ in out.values())
    return res


def line(name, kw, m):
    s = []
    if 'pseudo' in m:
        p = m['pseudo']; v = p['vs_ref']
        s.append(f"pseudo F1@8 {p['all']['F1@8']:.4f}({v['F1@8']['diff']:+.4f}) F1@4 {p['all']['F1@4']:.4f}({v['F1@4']['diff']:+.4f}) "
                 f"R@8 {p['all']['R@8']:.4f} P@8 {p['all']['P@8']:.4f} |dn| {p['all']['count_absdiff']:.3f}({v['count_absdiff']['diff']:+.3f}) "
                 f"rest {p['rest']['count_absdiff']:.3f} move {p['move']['count_absdiff']:.3f} ev {p['all']['events_per100']:.2f} "
                 f"low P@8 {p['low']['P@8'] or 0:.2f} @4 {p['low']['P@4'] or 0:.2f} n {int(p['low']['n_arms'])} {p['accuracy']}")
    for c, d in m['clips'].items():
        s.append(f"{c} n {d['count_mean']:.2f} |dn| {d['count_absdiff']:.3f}{'*' if d['vs_ref']['count_absdiff']['sig'] else ''} "
                 f"ev {d['events_per100']:.2f}{'*' if d['vs_ref']['events_per100']['sig'] else ''}")
    return f"{name} {json.dumps(kw, sort_keys=True)} | " + ' | '.join(s)


def objective(m):
    p = m['pseudo']
    ok = p['accuracy'] == 'ok' and p['vs_ref']['F1@4']['diff'] >= -0.003
    return ok, p['all']['count_absdiff'] + m['clips']['sleepy_t04A']['count_absdiff']


def sweep(configs, tag, pool, seqs, batch=12):
    logp = HERE / 'logs' / f'{tag}.jsonl'; logp.parent.mkdir(exist_ok=True)
    done = {}
    if logp.exists():
        for l in open(logp):
            r = json.loads(l); done[r['name']] = r
    todo = [(n, kw) for n, kw in configs if n not in done]
    idx = [k for k, (n, c, _, _) in enumerate(UNITS) if (c['kind'] == 'pseudo' and n in set(seqs)) or
           (c['kind'] == 'clip' and n in APPROVED)]
    order = sorted(idx, key=lambda k: -UNITS[k][1]['n_frames'])          # long clips first
    for b in range(0, len(todo), batch):
        part = todo[b:b + batch]
        t0 = time.time()
        jobs = [(k, kw) for k in order for _, kw in part]
        res = pool.map(_proc_job2, [(c, k, kw) for c, (_, kw) in enumerate(part) for k in order], chunksize=1)
        outs = [dict() for _ in part]
        for c, name, o, dt in res:
            outs[c][name] = (o, dt)
        tp = time.time() - t0
        for (name, kw), out in zip(part, outs):
            t1 = time.time()
            m = score(out, pool, seqs, APPROVED)
            ok, obj = objective(m)
            r = dict(name=name, kw=kw, ok=ok, obj=obj, metrics=m, wall_s=round(time.time() - t1 + tp / len(part), 1))
            with open(logp, 'a') as f:
                f.write(json.dumps(r, default=float) + '\n')
            with open(HERE / 'logs' / f'{tag}.txt', 'a') as f:
                f.write(f"{'OK ' if ok else 'BAD'} obj {obj:.3f} " + line(name, kw, m) + '\n')
            print(f"{name} ok={ok} obj={obj:.3f} {r['wall_s']}s", flush=True)
            done[name] = r
    return [done[n] for n, _ in configs]


def _proc_job2(args):
    c, k, kw = args
    name, o, dt = _proc_job((k, kw))
    return c, name, o, dt


def main():
    global UNITS
    ap = argparse.ArgumentParser()
    ap.add_argument('mode'); ap.add_argument('--kw', default='{}'); ap.add_argument('--name')
    ap.add_argument('--folds', default='A'); ap.add_argument('--clips', default='approved')
    a = ap.parse_args()
    clips = APPROVED if a.clips == 'approved' else ALL_CLIPS if a.clips == 'all' else a.clips.split(',')
    UNITS = load_units(ALL_CLIPS)
    seqsA = [s for s in sorted(SEQ_ROWS) if fold_of(s) == 'A']
    with Pool(NPROC) as pool:
        if a.mode == 'stage1':
            cfgs = []
            for lo in (0.10, 0.15, 0.20, 0.25):
                for r in (5.0, 8.0):
                    for al in (1.0, 0.5, 0.3):
                        cfgs.append((f's1_lo{lo}_r{r}_a{al}', dict(tau_lo=lo, r=r, alpha=al, tau_hi=0.31, tau_birth=0.31,
                                                                    tau_keep=0.31, min_hits=1, max_age=1, gate=16.0)))
            sweep(cfgs, 'stage1', pool, seqsA)
        elif a.mode == 'stage1b':      # extension (logged): alpha below the stage-1 grid, r = 5 only
            cfgs = [(f's1b_lo{lo}_r5.0_a{al}', dict(tau_lo=lo, r=5.0, alpha=al, tau_hi=0.31, tau_birth=0.31, tau_keep=0.31,
                                                    min_hits=1, max_age=1, gate=16.0))
                    for lo in (0.10, 0.15) for al in (0.2, 0.1)]
            sweep(cfgs, 'stage1b', pool, seqsA)
        elif a.mode == 'stage2':
            # bases = the 3 best stage-1 configs by the fixed rule. Budget (CPU shared, ~2 min/config): the best base
            # that does not lower fold-A R@8 gets the full grid (54 distinct configs; tau_instant only matters when
            # min_hits = 2); the other bases get tau_birth {0.31, 0.35} x max_age {0, 1, 2} (min_hits 1, gate 16).
            s1 = [json.loads(l) for l in open(HERE / 'logs' / 'stage1.jsonl')]
            ok = sorted([r for r in s1 if r['ok']], key=lambda r: r['obj'])[:3]
            full = [r for r in ok if r['metrics']['pseudo']['vs_ref']['R@8']['diff'] >= 0][0]
            print('stage2 bases:', [r['name'] for r in ok], 'full grid on', full['name'], flush=True)
            cfgs = []
            for b in ok:
                for tb in (0.31, 0.35, 0.40):
                    for mh, tis in ((1, (0.40,)), (2, (0.40, 0.50))):     # tau_instant is inert when min_hits == 1
                        for ti in tis:
                            for ma in (0, 1, 2):
                                for g in (12.0, 16.0):
                                    if b is not full and not (tb in (0.31, 0.35) and mh == 1 and g == 16.0):
                                        continue
                                    kw = dict(b['kw'], tau_birth=tb, tau_instant=ti, min_hits=mh, max_age=ma, gate=g)
                                    cfgs.append((f"s2_{b['name'][3:]}_tb{tb}_mh{mh}_ti{ti}_ma{ma}_g{g}", kw))
            cfgs.sort(key=lambda c: 0 if c[0].startswith('s2_' + full['name'][3:]) else 1)
            print(len(cfgs), 'configs', flush=True)
            sweep(cfgs, 'stage2', pool, seqsA)
        elif a.mode == 'one':
            kw = json.loads(a.kw)
            folds = a.folds.split(',')
            seqs = [s for s in sorted(SEQ_ROWS) if fold_of(s) in folds]
            out = run(kw, pool, set(seqs), clips)
            m = score(out, pool, seqs, clips)
            od = HERE / 'runs' / a.name; od.mkdir(parents=True, exist_ok=True)
            json.dump(dict(kw=kw, folds=folds, metrics=m), open(od / f'metrics_{"".join(folds)}.json', 'w'), indent=1, default=float)
            print(line(a.name, kw, m), flush=True)
            if folds == ['A', 'B']:      # full set -> harness-format predictions + per-arm meta
                pp = {}; meta = {}
                for n, (o, _) in out.items():
                    frames = [f for nn, ctx, f, _ in UNITS if nn == n][0]
                    for f, e in zip(frames, o):
                        meta[f['uid']] = e['_meta']
                        if n in SEQ_ROWS:
                            pp[f['uid']] = e
                    if n not in SEQ_ROWS:
                        dump_preds({f['uid']: e for f, e in zip(frames, o)}, od / 'preds_clips' / f'{n}.json')
                dump_preds(pp, od / 'preds_pseudo.json')
                json.dump(meta, open(od / 'meta.json', 'w'), separators=(',', ':'))


if __name__ == '__main__':
    main()
