#!/usr/bin/env python3
"""Single-frame val (478 real crops) F1@8 / F1@4 of ens_vote configs, from harness cache/{h9,d4}/val_internals.npz.
Scoring = harness/score.py semantics (paper match_arms, pooled TP/FP/FN). Writes val/val_grid.jsonl (every config)
and, with --write CFGJSON, val/val_preds_<tag>.json that can be passed to harness/score.py --pred.
"""
import argparse, itertools, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cand  # noqa: E402
from common import CACHE, match_arms  # noqa: E402

ROOT = Path('$CAMPAIGN')


def load_frames():
    z = np.load(CACHE / 'h9' / 'val_internals.npz')
    uids = [str(u) for u in z['uid']]
    arr = {k: z[k] for k in ('ctrl', 'score', 'nms_m')}
    frames = [dict(uid=u, **{k: v[i] for k, v in arr.items()}) for i, u in enumerate(uids)]
    cand.attach_d4(frames, dict(kind='val', name='val'))
    return frames


def score(preds, rows):
    out = {}
    for tol in (8.0, 4.0):
        tot = np.zeros(3)
        for r in rows:
            gt = [np.asarray(g, np.float32) for g in r['arms_gt']]
            dec = [np.asarray(d, np.float32).reshape(-1, 2) for d in preds[r['uid']]]
            m = match_arms(dec, gt, tol)
            tot += [m['tp'], m['fp'], m['fn']]
        tp, fp, fn = tot
        p, rc = tp / (tp + fp), tp / (tp + fn)
        out[f'F1@{int(tol)}'] = round(2 * p * rc / (p + rc), 4); out[f'P@{int(tol)}'] = round(p, 4); out[f'R@{int(tol)}'] = round(rc, 4)
    out['arms_per_crop'] = round(float(np.mean([len(preds[r['uid']]) for r in rows])), 3)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--write'); ap.add_argument('--tag', default='chosen')
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(ROOT / 'data' / 'val.jsonl')]
    frames = load_frames()
    assert {f['uid'] for f in frames} == {r['uid'] for r in rows}
    (HERE / 'val').mkdir(exist_ok=True)
    pre = {m: [cand.frame_pre(f, m) for f in frames] for m in (6.0, 8.0)}

    def run(cfg):
        P = {}
        for f, p in zip(frames, pre[cfg['m']]):
            zf = cand.fuse(p, cfg['w'], cfg['z_miss'], cfg['add_d4'])
            P[f['uid']] = cand.geometry(p, cand.select(p, zf, cfg['theta'], 5.0), cfg.get('geom', 'h9'))
        return P
    if a.write:
        cfg = json.loads(a.write)
        P = run(cfg)
        json.dump({u: [np.round(x, 3).tolist() for x in v] for u, v in P.items()}, open(HERE / 'val' / f'val_preds_{a.tag}.json', 'w'))
        print(a.tag, cfg, score(P, rows))
        return
    cfgs = [dict(w=1.0, theta=0.0, z_miss=-2.0, add_d4=False, m=6.0, geom='h9')]
    cfgs += [dict(w=w, theta=th, z_miss=zm, add_d4=ad, m=m, geom=g) for w, th, zm, ad, m, g in
             itertools.product((0.5, 0.65, 0.8), (-0.3, 0.0, 0.3), (-2.0, -4.0), (False, True), (6.0, 8.0), ('h9', 'avg'))]
    with open(HERE / 'val' / 'val_grid.jsonl', 'w') as fo:
        for cfg in cfgs:
            r = dict(cfg=cfg, **score(run(cfg), rows))
            fo.write(json.dumps(r) + '\n')
    print('wrote', len(cfgs), 'configs; raw H9 row:', open(HERE / 'val' / 'val_grid.jsonl').readline().strip())


if __name__ == '__main__':
    main()
