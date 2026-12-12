"""Verifier-only scorer for verify_lag.py outputs (pseudo_move_regen.pkl, clip_regen.pkl). Reads pseudo GT.
Outputs verify_lag.json: regeneration diff vs saved preds, per-stride F1 + lag stats (all / fold B), clip count deltas."""
import json, sys, os, pickle, hashlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '1')
T = Path('$CAMPAIGN/ours_hc/temporal')
sys.path.insert(0, str(T / 'harness'))
from common import match_arms  # noqa
OUT = T / 'verify_smooth_gap'
METHS = ['h9', 'G2', 'W3', 'OE', 'spec']
SAVED = {'G2': 'smooth_gap_rts_W3_G2', 'W3': 'smooth_rts_W3', 'OE': 'smooth_oneeuro_causal', 'spec': 'smooth_rts_specICP'}
BINS = [0, 2, 4, 8, 16, 1e9]
LAB = {}
for l in open(T / 'harness' / 'pseudo' / 'labels.jsonl'):
    r = json.loads(l); LAB[r['uid']] = r


def fold_of(g):
    return 'A' if int(hashlib.sha1(g.encode()).hexdigest()[:8], 16) % 2 == 0 else 'B'


def src(p, c):
    return np.asarray(p, float) * (c['side'] / 512.0) + np.array([c['left'], c['top']])


def tip_of(p, g):
    return p[-1] if np.linalg.norm(p[-1] - g[-1]) + np.linalg.norm(p[0] - g[0]) <= np.linalg.norm(p[0] - g[-1]) + np.linalg.norm(p[-1] - g[0]) else p[0]


def score_unit(args):
    name, stride, uids, o = args
    rows = [LAB[u] for u in uids]
    fold = fold_of(rows[0]['split_group_id'])
    out = {}
    for meth in METHS:
        acc = np.zeros((2, 3)); err = defaultdict(list); cp, cn, sg = [], [], []
        for i, r in enumerate(rows):
            dec = [np.asarray(a, np.float32) for a in o[meth][i]]
            gt = [np.asarray(g, np.float32) for g in r['arms_gt']]
            m4 = match_arms(dec, gt, 4.0); m8 = match_arms(dec, gt, 8.0)
            acc[0] += [m8['tp'], m8['fp'], m8['fn']]; acc[1] += [m4['tp'], m4['fp'], m4['fn']]
            if i == 0 or i == len(rows) - 1:
                continue
            for pi, gi, c in m8['matches']:
                g0 = src(gt[gi], r['crop']); gp = src(rows[i - 1]['arms_gt'][gi], rows[i - 1]['crop'])
                gn = src(rows[i + 1]['arms_gt'][gi], rows[i + 1]['crop'])
                tp_ = tip_of(src(dec[pi], r['crop']), g0)
                mv = 0.5 * (np.linalg.norm(g0[-1] - gp[-1]) + np.linalg.norm(gn[-1] - g0[-1]))
                e = float(np.linalg.norm(tp_ - g0[-1]))
                err[int(np.searchsorted(BINS, mv, side='right') - 1)].append(e)
                if mv > 4:
                    cp.append(np.linalg.norm(tp_ - gp[-1]) < e); cn.append(np.linalg.norm(tp_ - gn[-1]) < e)
                    v = gn[-1] - gp[-1]; v = v / (np.linalg.norm(v) + 1e-9)
                    sg.append(float((tp_ - g0[-1]) @ v))
        out[meth] = dict(acc=acc, err=dict(err), cp=cp, cn=cn, sg=sg)
    return stride, fold, out


def main():
    res = pickle.load(open(OUT / 'pseudo_move_regen.pkl', 'rb'))
    cres = pickle.load(open(OUT / 'clip_regen.pkl', 'rb'))
    # regeneration diff
    diff = {}
    for k, d in SAVED.items():
        sp = json.load(open(T / 'cand_smooth_gap' / 'results' / d / 'preds_pseudo.json'))
        mis, maxd = 0, 0.0
        for n, s, uids, o in res:
            if s != 1:
                continue
            for u, A in zip(uids, o[k]):
                B = [np.asarray(a) for a in (sp[u]['arms'] if isinstance(sp[u], dict) else sp[u])]
                if len(A) != len(B):
                    mis += 1; continue
                for a, b in zip(A, B):
                    if len(a) == len(b):
                        maxd = max(maxd, float(np.abs(a - b).max()))
        cl = {}
        for n, c in cres.items():
            sc = json.load(open(T / 'cand_smooth_gap' / 'results' / d / 'preds_clips' / f'{n}.json'))
            cl[n] = int(sum(len(A) != len(sc[u]['arms'] if isinstance(sc[u], dict) else sc[u]) for u, A in zip(c['uids'], c[k])))
        diff[k] = dict(pseudo_move_count_mismatch=mis, pseudo_move_maxabs=round(maxd, 3), clip_count_mismatch=cl)
    print(json.dumps(diff), flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 24) as pool:
        sc = pool.map(score_unit, res, chunksize=2)
    S = {}
    for meth in METHS:
        for stride in (1, 2, 3):
            for fold in ('all', 'B'):
                parts = [o[meth] for s, f, o in sc if s == stride and (fold == 'all' or f == 'B')]
                acc = sum(p['acc'] for p in parts)
                f1 = [2 * a[0] / (2 * a[0] + a[1] + a[2]) for a in acc]
                err = defaultdict(list)
                for p in parts:
                    for b, v in p['err'].items():
                        err[b] += v
                cp = sum((p['cp'] for p in parts), []); cn = sum((p['cn'] for p in parts), []); sg = sum((p['sg'] for p in parts), [])
                S[f'{meth}|s{stride}|{fold}'] = dict(
                    F1_8=round(f1[0], 4), F1_4=round(f1[1], 4),
                    tip_err_by_motion={f'{BINS[b]}-{BINS[b+1]}': [len(v), round(float(np.mean(v)), 3)] for b, v in sorted(err.items())},
                    closer_prev=round(float(np.mean(cp)), 3) if cp else None, closer_next=round(float(np.mean(cn)), 3) if cn else None,
                    signed_along_motion=round(float(np.mean(sg)), 3) if sg else None, n_mv4=len(sg))
    cnt = {}
    for n, c in cres.items():
        for k in SAVED:
            d = np.array([len(a) - len(b) for a, b in zip(c[k], c['h9'])])
            cnt[f'{k}|{n}'] = dict(min=int(d.min()), max=int(d.max()), mean=round(float(d.mean()), 3),
                                   n_filled=int(sum(sum(f) for f in c[k + '_filled'])))
    json.dump(dict(regen=diff, lag=S, count=cnt), open(OUT / 'verify_lag.json', 'w'), indent=1)
    for k, v in S.items():
        print(k, v['F1_8'], v['F1_4'], 'cp', v['closer_prev'], 'cn', v['closer_next'], 'sgn', v['signed_along_motion'], v['tip_err_by_motion'])
    print(json.dumps(cnt))


if __name__ == '__main__':
    main()
