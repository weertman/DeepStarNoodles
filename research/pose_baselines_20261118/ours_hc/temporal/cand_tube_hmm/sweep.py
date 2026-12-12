#!/usr/bin/env python3
"""Local runner + staged sweep for tube_hmm (writes only inside cand_tube_hmm/).

Same input as harness/run_postproc.py (api.iter_units('h9', internals=True)), same process() contract (cand.run is
what cand.process calls), scored with the harness's own evaluate.py functions (imported, unchanged).
The config-independent parts (ICP motions, tubes at tau_floor 0.10 for G = 0, 1, 2) are built once per unit and cached.

Fold A / fold B and the selection rule are those of cand_byte_hyst (copied, fixed before any sweep):
  fold A = pseudo sequences whose split_group_id g has int(sha1('foldA' + g)) even (83 seqs), fold B = the rest (77).
  rule (byte_hyst): ok = fold-A pseudo ACCURACY ok (no F1@8/F1@4 drop > 0.005 with CI excluding 0) and
        dF1@4 >= -0.003; objective = fold-A pseudo |dn| + sleepy_t04A |dn| (minimised).
  extra guard here (arm-dropping): dR@8 >= -0.005 on fold A.  Both verdicts are logged for every config.

python sweep.py build                      # cache motions + tubes
python sweep.py stage NAME                 # run a named stage (see STAGES) on fold A + the 2 approved clips
python sweep.py final --kw '{...}' --name N  # all 160 seqs + 6 clips, harness-format predictions + provenance report
"""
import argparse, hashlib, json, os, pickle, sys, time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
H = HERE.parent / 'harness'
sys.path.insert(0, str(H)); sys.path.insert(0, str(HERE))
os.environ.setdefault('OMP_NUM_THREADS', '1')
import api  # noqa: E402
import evaluate as ev  # noqa: E402
from common import dump_preds, match_arms, load_arms, CACHE  # noqa: E402
import cand  # noqa: E402

APPROVED = ['flip_i2', 'sleepy_t04A']
ALL_CLIPS = ['flip_i2', 'sleepy_t04A', 'flip_i3_R1W1', 'flip_i9_R3W1', 'sleepy_t04B', 'sleepy_t06C']
NPROC = int(os.environ.get('NPROC', 16))
LABELS = [json.loads(l) for l in open(H / 'pseudo' / 'labels.jsonl')]
SEQ_ROWS = defaultdict(list)
for _r in LABELS:
    SEQ_ROWS[_r['seq']].append(_r)
for _s in SEQ_ROWS:
    SEQ_ROWS[_s].sort(key=lambda r: r['t'])
DROP = ('anchor_logit', 'tip_logit', 'support', 'centreline', 'anc', 'hv', 'ptype', 'rank', 'supp_by')


def fold_of(seq):
    g = SEQ_ROWS[seq][0]['split_group_id']
    return 'A' if int(hashlib.sha1(('foldA' + g).encode()).hexdigest(), 16) % 2 == 0 else 'B'


UNITS = {}     # name -> (ctx, frames)
BUILDS = {}    # name -> {G: build}  (tau_floor 0.10) and 'id' (tau_floor 0.31, G 0)
RAW = {}       # name -> raw h9 entries


def load_units():
    for n, c, f in list(api.iter_units('h9', ('pseudo',), True)) + list(api.iter_units('h9', ('clips',), True, clips=ALL_CLIPS)):
        for fr in f:
            for k in DROP:
                fr.pop(k, None)
        UNITS[n] = (c, f)


def _build_job(name):
    ctx, fr = UNITS[name]
    out = {}
    b2 = cand.build(fr, ctx, 0.10, 2)
    mot = b2['motions']
    out[2] = b2
    out[1] = cand.build(fr, ctx, 0.10, 1, motions=mot)
    out[0] = cand.build(fr, ctx, 0.10, 0, motions=mot)
    out['id'] = cand.build(fr, ctx, 0.31, 0, motions=mot)
    return name, out


def ensure_builds(pool):
    p = HERE / 'cache' / 'builds.pkl'
    if p.exists():
        BUILDS.update(pickle.load(open(p, 'rb')))
    todo = [n for n in UNITS if n not in BUILDS]
    if todo:
        t0 = time.time()
        for n, b in pool.imap_unordered(_build_job, sorted(todo, key=lambda n: -len(UNITS[n][1])), chunksize=1):
            BUILDS[n] = b
        p.parent.mkdir(exist_ok=True); pickle.dump(BUILDS, open(p, 'wb'))
        print(f'built {len(todo)} units in {time.time() - t0:.0f}s', flush=True)


def built_for(name, kw):
    if kw.get('tau_floor', 0.10) == 0.31 and kw.get('G', 1) == 0:
        return BUILDS[name]['id']
    assert kw.get('tau_floor', 0.10) == 0.10
    return BUILDS[name][kw.get('G', cand.DEFAULTS['G'])]


def provenance(frames, res, rows=None):
    """Counts (and, with GT rows, TP flags at 8 / 4 px) of: sub-threshold observed arms emitted, interpolated gap arms,
    H9-kept arms removed."""
    c = defaultdict(float)
    for t, (f, r) in enumerate(zip(frames, res)):
        out_k = {k for kind, k, _ in r['_meta'] if kind == 'o'}
        kept = set(np.flatnonzero(f['keep']).tolist())
        removed = sorted(kept - out_k)
        kinds = ['low' if (kind == 'o' and s < cand.TAU) else 'interp' if kind == 'i' else 'hi' for kind, _, s in r['_meta']]
        for kd in kinds:
            c[f'n_{kd}'] += 1
        c['n_removed'] += len(removed)
        if rows is not None:
            G = [np.asarray(g, np.float64) for g in rows[t]['arms_gt']]
            P = load_arms(r['arms'])
            raw = load_arms(f['polys'])
            pos = {k: i for i, k in enumerate(np.flatnonzero(f['keep']))}
            for tol in (8.0, 4.0):
                tp = {i for i, _, _ in match_arms(P, G, tol)['matches']}
                for i, kd in enumerate(kinds):
                    c[f'tp{int(tol)}_{kd}'] += int(i in tp)
                tpr = {i for i, _, _ in match_arms(raw, G, tol)['matches']}
                c[f'tp{int(tol)}_removed'] += sum(int(pos[k] in tpr) for k in removed)
    return dict(c)


def twin_diff(frames, res_on, res_off, rows):
    """Arms present without the twin rule but absent with it, and whether they were TPs in the no-twin output."""
    c = defaultdict(float)
    for t, (a, b) in enumerate(zip(res_on, res_off)):
        ka = set(zip(a['ids'], [m[1] for m in a['_meta']]))
        gone = [i for i, key in enumerate(zip(b['ids'], [m[1] for m in b['_meta']])) if key not in ka]
        c['n_twin'] += len(gone)
        if rows is not None and gone:
            G = [np.asarray(g, np.float64) for g in rows[t]['arms_gt']]
            for tol in (8.0, 4.0):
                tp = {i for i, _, _ in match_arms(load_arms(b['arms']), G, tol)['matches']}
                c[f'tp{int(tol)}_twin'] += sum(int(i in tp) for i in gone)
    return dict(c)


def _seq_job(args):
    name, cfgs = args
    ctx, fr = UNITS[name]; rows = SEQ_ROWS[name]
    outs = []
    for kw in cfgs:
        log = []
        res, info = cand.run(fr, ctx, built=built_for(name, kw), log=log, **kw)
        u = ev.eval_seq((rows, [dict(arms=r['arms'], ids=r['ids']) for r in res]))
        u['prov'] = provenance(fr, res, rows)
        if kw.get('twin'):
            res0, _ = cand.run(fr, ctx, built=built_for(name, kw), **dict(kw, twin=False))
            u['prov'].update(twin_diff(fr, res, res0, rows))
            u['prov']['n_twin_tubes'] = len(info['suppressed'])
        outs.append(u)
    return name, outs


def _clip_job(args):
    name, kw, keep = args
    ctx, fr = UNITS[name]
    log = []
    res, info = cand.run(fr, ctx, built=built_for(name, kw), log=log, **kw)
    preds = {f['uid']: dict(arms=r['arms'], ids=r['ids']) for f, r in zip(fr, res)}
    meta = {f['uid']: [[m[0], m[1], round(float(m[2]), 4)] for m in r['_meta']] for f, r in zip(fr, res)}

    class P:
        @staticmethod
        def map(fn, it, chunksize=1):
            return list(map(fn, it))
    U = ev.clip_units(preds, name, P)
    d = ev.clip_summary(U, name)
    d['vs_ref'] = ev.clip_compare(U, ref_clip(name), name)
    d['prov'] = provenance(fr, res)
    if kw.get('twin'):
        res0, _ = cand.run(fr, ctx, built=built_for(name, kw), **dict(kw, twin=False))
        d['prov'].update(twin_diff(fr, res, res0, None)); d['prov']['n_twin_tubes'] = len(info['suppressed'])
    return name, d, ((preds, meta) if keep else None), (log if keep else None)


_REFC = {}


def ref_clip(name):
    if name not in _REFC:
        p = HERE / 'cache' / f'ref_clip_{name}.pkl'
        if p.exists():
            _REFC[name] = pickle.load(open(p, 'rb'))
        else:
            class P:
                @staticmethod
                def map(fn, it, chunksize=1):
                    return list(map(fn, it))
            _REFC[name] = ev.clip_units(json.load(open(CACHE / 'h9' / 'clips' / f'{name}.json')), name, P)
            pickle.dump(_REFC[name], open(p, 'wb'))
    return _REFC[name]


def _ref_seq_job(name):
    rp = RAWP
    return name, ev.eval_seq((SEQ_ROWS[name], [rp[r['uid']] for r in SEQ_ROWS[name]]))


RAWP = None


def ref_seqs(pool, seqs):
    p = HERE / 'cache' / 'ref_seqs.pkl'
    R = pickle.load(open(p, 'rb')) if p.exists() else {}
    need = [s for s in seqs if s not in R]
    if need:
        R.update(dict(pool.map(_ref_seq_job, need, chunksize=2)))
        pickle.dump(R, open(p, 'wb'))
    return R


def summarise_pseudo(U, seqs, R):
    meta = [dict(seq=s, regime=SEQ_ROWS[s][0]['regime'], group=SEQ_ROWS[s][0]['split_group_id'],
                 family=SEQ_ROWS[s][0]['source_family'], stratum=SEQ_ROWS[s][0]['stratum']) for s in seqs]
    Rr = [R[s] for s in seqs]
    PV = [u.get('prov', {}) for u in U]
    U = [{k: v for k, v in u.items() if k != 'prov'} for u in U]
    d = {'all': ev.pseudo_summary(U, meta), 'vs_ref': ev.pseudo_compare(U, Rr, meta)}
    for rg in ('rest', 'move'):
        sel = [k for k, m in enumerate(meta) if m['regime'] == rg]
        d[rg] = ev.pseudo_summary([U[k] for k in sel], [meta[k] for k in sel])
        d[f'vs_ref_{rg}'] = ev.pseudo_compare([U[k] for k in sel], [Rr[k] for k in sel], [meta[k] for k in sel])
    pv = defaultdict(float)
    for pvu in PV:
        for k, v in pvu.items():
            pv[k] += v
    prov = dict(pv)
    for kd in ('low', 'interp', 'removed', 'twin'):
        n = pv.get(f'n_{kd}', 0)
        prov[f'P8_{kd}'] = pv.get(f'tp8_{kd}', 0) / n if n else None
        prov[f'P4_{kd}'] = pv.get(f'tp4_{kd}', 0) / n if n else None
    d['prov'] = prov
    loss = [k for k in ('F1@8', 'F1@4') if d['vs_ref'][k]['diff'] < -0.005 and d['vs_ref'][k]['sig']]
    d['accuracy'] = 'LOSS(' + ','.join(loss) + ')' if loss else 'ok'
    return d


def evaluate_cfgs(pool, cfgs, seqs, clips):
    """-> list of metrics dicts (one per cfg)."""
    R = ref_seqs(pool, seqs)
    for c in clips:
        ref_clip(c)
    CH = 6
    jobs = [(s, cfgs[i:i + CH]) for s in seqs for i in range(0, len(cfgs), CH)]
    cjobs = [(c, kw, False) for kw in cfgs for c in clips]
    per = defaultdict(dict)
    asy_c = pool.map_async(_clip_job, cjobs, chunksize=1)
    for (s, chunk), (_, outs) in zip(jobs, pool.imap(_seq_job, jobs, chunksize=1)):
        i0 = cfgs.index(chunk[0]) if False else None
        for kw, u in zip(chunk, outs):
            per[json.dumps(kw, sort_keys=True)].setdefault('U', {})[s] = u
    for (c, kw, _), (name, d, _, _) in zip(cjobs, asy_c.get()):
        per[json.dumps(kw, sort_keys=True)].setdefault('clips', {})[c] = d
    res = []
    for kw in cfgs:
        k = json.dumps(kw, sort_keys=True)
        m = {'clips': per[k].get('clips', {})}
        if seqs:
            m['pseudo'] = summarise_pseudo([per[k]['U'][s] for s in seqs], seqs, R)
        res.append(m)
    return res


def verdict(m):
    p = m['pseudo']; v = p['vs_ref']
    ok_bh = p['accuracy'] == 'ok' and v['F1@4']['diff'] >= -0.003
    ok = ok_bh and v['R@8']['diff'] >= -0.005
    obj = p['all']['count_absdiff'] + m['clips']['sleepy_t04A']['count_absdiff']
    return ok_bh, ok, obj


def line(name, kw, m):
    s = []
    p = m['pseudo']; v = p['vs_ref']; pv = p['prov']
    f2 = lambda x: 'NA' if x is None else f'{x:.2f}'
    s.append(f"A F1@8 {p['all']['F1@8']:.4f}({v['F1@8']['diff']:+.4f}) F1@4 {p['all']['F1@4']:.4f}({v['F1@4']['diff']:+.4f}) "
             f"R@8 {p['all']['R@8']:.4f}({v['R@8']['diff']:+.4f}) P@8 {p['all']['P@8']:.4f} |dn| {p['all']['count_absdiff']:.3f}"
             f"({v['count_absdiff']['diff']:+.3f}{'*' if v['count_absdiff']['sig'] else ''}) rest {p['rest']['count_absdiff']:.3f} "
             f"move {p['move']['count_absdiff']:.3f} ev {p['all']['events_per100']:.2f}{'*' if v['events_per100']['sig'] else ''} "
             f"dupblk {p['all']['dup_blink_per100']:.2f} detflk {p['all']['det_flicker_per100']:.2f} "
             f"low n{int(pv.get('n_low', 0))} P8 {f2(pv['P8_low'])} interp n{int(pv.get('n_interp', 0))} P8 {f2(pv['P8_interp'])} "
             f"rm n{int(pv.get('n_removed', 0))} P8 {f2(pv['P8_removed'])}"
             + (f" twin n{int(pv.get('n_twin', 0))} P8 {f2(pv['P8_twin'])}" if 'n_twin' in pv else '') + f" {p['accuracy']}")
    for c, d in m['clips'].items():
        s.append(f"{c} n {d['count_mean']:.2f} |dn| {d['count_absdiff']:.3f}{'*' if d['vs_ref']['count_absdiff']['sig'] else ''} "
                 f"ev {d['events_per100']:.2f}{'*' if d['vs_ref']['events_per100']['sig'] else ''} "
                 f"s+m {d['split_per100'] + d['merge_per100']:.2f} a+v {d['appear_per100'] + d['vanish_per100']:.2f}")
    return f"{name} {json.dumps(kw, sort_keys=True)} | " + ' | '.join(s)


def cfg_name(kw):
    if kw['mode'] == 'seqnms':
        n = f"seq_l{kw['lam']}_G{kw['G']}"
    else:
        n = f"hmm_b{kw['beta']}_c{kw['c_sw']}_G{kw['G']}_bg{kw['beta_gap']}"
        if kw.get('tau_floor', 0.10) != 0.10:
            n += f"_tf{kw['tau_floor']}"
    if kw.get('tau', 0.31) != 0.31:
        n += f"_tau{kw['tau']}"
    if kw.get('pad', True) is False:
        n += '_nopad'
    if kw.get('twin'):
        n += f"_twin{kw['c_cont']}"
    return n


def stage_configs(stage):
    if stage == 'identity':
        return [dict(mode='hmm', tau_floor=0.31, G=0, c_sw=0.0, beta=1.0, beta_gap=0.5)]
    if stage == 'grid':
        C = [dict(mode='hmm', beta=b, c_sw=c, G=g, beta_gap=bg) for b in (0.5, 1.0, 2.0) for c in (0.5, 1.0, 2.0, 4.0)
             for g in (0, 1, 2) for bg in (0.5, 1.0)]
        C += [dict(mode='seqnms', lam=l, G=g) for l in (0.5, 1.0) for g in (0, 1, 2)]
        return C
    if stage == 'ext':     # extension after the spec grid: decision tau and padding (logged as a deviation)
        rows = [json.loads(l) for l in open(HERE / 'logs' / 'grid.jsonl')]
        okb = sorted([r for r in rows if r['ok_bh']], key=lambda r: r['obj'])
        base = [r['kw'] for r in okb if r['kw']['mode'] == 'hmm'][:3] + [r['kw'] for r in okb if r['kw']['mode'] == 'seqnms'][:1]
        # plus the two hmm configs with the smallest recall loss among those with obj < 0.2 (recall-guard candidates)
        rl = sorted([r for r in okb if r['kw']['mode'] == 'hmm' and r['obj'] < 0.2 and r['kw'] not in base],
                    key=lambda r: -r['metrics']['pseudo']['vs_ref']['R@8']['diff'])
        base += [r['kw'] for r in rl[:2]]
        C = []
        for kw in base:
            for tau in (0.31, 0.29, 0.27):
                for pad in ((True, False) if kw['mode'] == 'hmm' else (True,)):
                    if tau == 0.31 and pad:
                        continue
                    C.append(dict(kw, tau=tau, pad=pad))
        return C
    if stage == 'twin':
        rows = [json.loads(l) for f in ('grid', 'ext') if (HERE / 'logs' / f'{f}.jsonl').exists() for l in open(HERE / 'logs' / f'{f}.jsonl')]
        ok = sorted([r for r in rows if r['ok']], key=lambda r: r['obj'])
        seen, uniq = set(), []          # beta/c_sw/beta_gap only matter as ratios: drop exact metric duplicates
        for r in ok:
            sig = (round(r['obj'], 6), round(r['metrics']['pseudo']['all']['F1@8'], 6))
            if sig not in seen:
                seen.add(sig); uniq.append(r)
        hm = [r['kw'] for r in uniq if r['kw']['mode'] == 'hmm'][:2]
        sq = [r['kw'] for r in uniq if r['kw']['mode'] == 'seqnms'][:1]
        C = [dict(kw, twin=True, c_cont=cc) for kw in hm + sq for cc in (2.0, 3.0, 4.0)]
        # controls: per-frame threshold only (c_sw = 0, no gap), same candidate floor -> what the tau shift alone does
        C += [dict(mode='hmm', beta=1.0, c_sw=0.0, G=0, beta_gap=0.5, tau=t) for t in (0.29, 0.27)]
        return C
    raise SystemExit(stage)


def run_stage(stage, pool):
    cfgs = stage_configs(stage)
    logp = HERE / 'logs' / f'{stage}.jsonl'; logp.parent.mkdir(exist_ok=True)
    done = {json.loads(l)['name'] for l in open(logp)} if logp.exists() else set()
    todo = [kw for kw in cfgs if cfg_name(kw) not in done]
    seqsA = [s for s in sorted(SEQ_ROWS) if fold_of(s) == 'A']
    B = 12
    for i in range(0, len(todo), B):
        chunk = todo[i:i + B]; t0 = time.time()
        ms = evaluate_cfgs(pool, chunk, seqsA, APPROVED)
        for kw, m in zip(chunk, ms):
            ok_bh, ok, obj = verdict(m)
            name = cfg_name(kw)
            with open(logp, 'a') as f:
                f.write(json.dumps(dict(name=name, kw=kw, ok_bh=ok_bh, ok=ok, obj=obj, metrics=m), default=float) + '\n')
            with open(HERE / 'logs' / f'{stage}.txt', 'a') as f:
                f.write(f"{'OK ' if ok else ('okBH' if ok_bh else 'BAD')} obj {obj:.3f} " + line(name, kw, m) + '\n')
        print(f'{stage}: {i + len(chunk)}/{len(todo)} configs, {time.time() - t0:.0f}s', flush=True)


def final(pool, kw, name):
    """All seqs (fold A and B separately and pooled) + all 6 clips; harness-format predictions; twin logs."""
    od = HERE / 'results' / name; od.mkdir(parents=True, exist_ok=True)
    seqs = sorted(SEQ_ROWS)
    m = {}
    for folds in (('A',), ('B',)):
        ss = [s for s in seqs if fold_of(s) in folds]
        m['fold' + ''.join(folds)] = evaluate_cfgs(pool, [kw], ss, [])[0]['pseudo']
    # predictions
    preds = {}
    logs = []
    for s in seqs:
        ctx, fr = UNITS[s]
        lg = []
        res, _ = cand.run(fr, ctx, built=built_for(s, kw), log=lg, **kw)
        logs += lg
        preds.update({f['uid']: dict(arms=r['arms'], ids=r['ids']) for f, r in zip(fr, res)})
    dump_preds(preds, od / 'preds_pseudo.json')
    cl = pool.map(_clip_job, [(c, kw, True) for c in ALL_CLIPS], chunksize=1)
    m['clips'] = {}
    (od / 'meta_clips').mkdir(exist_ok=True)
    for c, d, pr, lg in cl:
        m['clips'][c] = d
        dump_preds(pr[0], od / 'preds_clips' / f'{c}.json')
        json.dump(pr[1], open(od / 'meta_clips' / f'{c}.json', 'w'))
        logs += lg or []
    json.dump(dict(kw=kw, metrics=m), open(od / 'sweep_metrics.json', 'w'), indent=1, default=float)
    with open(HERE / 'logs' / f'twin_suppressed_{name}.jsonl', 'w') as f:
        for r in logs:
            f.write(json.dumps(r, default=float) + '\n')
    for k in ('foldA', 'foldB'):
        mm = {'pseudo': m[k], 'clips': m['clips']}
        print(k, line(name, kw, mm))


def main():
    global RAWP
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd'); ap.add_argument('stage', nargs='?')
    ap.add_argument('--kw', default='{}'); ap.add_argument('--name')
    a = ap.parse_args()
    load_units()
    RAWP = json.load(open(CACHE / 'h9' / 'pseudo_preds.json'))
    with Pool(NPROC) as pool:
        ensure_builds(pool)
    with Pool(NPROC) as pool:       # fork after builds are in memory
        if a.cmd == 'build':
            return
        if a.cmd == 'stage':
            run_stage(a.stage, pool)
        elif a.cmd == 'final':
            final(pool, json.loads(a.kw), a.name)


if __name__ == '__main__':
    main()
