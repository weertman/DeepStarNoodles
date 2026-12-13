"""Candidate-facing API: cached per-frame model outputs for every evaluation unit, without ground truth.

    import sys; sys.path.insert(0, '$CAMPAIGN/ours_hc/temporal/harness')
    from api import iter_units, basis, curves
    for name, ctx, frames in iter_units('h9', sets=('pseudo', 'clips'), internals=True):
        ...

A unit is one pseudo-video sequence (ctx['kind'] == 'pseudo', 32 frames) or one real clip (ctx['kind'] == 'clip').
ctx = {'kind', 'name', 'dt' (s between frames), 'base' (cached method), 'n_frames'}.
frames[t] = {'uid', 't', 'time_s', 'image' (absolute path, RGB 512x512; pseudo .jpg, clips .png),
             'crop' {left, top, side}: frame px u -> source px left/top + u * side/512 (pseudo: synthetic detector box
                    in a virtual source frame; the animal's own motion is NOT given),
             'polys' [ (100,2) float arrays ] the base model's kept arms, base -> tip, crop px,
             and with internals=True (h9 / d4 only): 'ctrl' (64,10,2), 'score' (64,), 'keep_tau', 'keep' (64,) bool,
             'supp_by' (64,) int, 'rank', 'anc' (64,2), 'hv' (64,), 'ptype' (64,), 'nms_m' (64,64),
             'anchor_logit', 'tip_logit', 'support', 'centreline' (64,64) maps at stride 8}.
Proposal k's polyline at n points = basis(n) @ ctrl[k]  (curves(frame, n) does all 64).
Clip frames with a detection gap are not consecutive in time: check time_s (dt mismatch = gap).
No ground truth is ever exposed here.
"""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from common import H, CACHE, available_clips, clip_cfg, clip_frames, load_arms

PSEUDO_DT = {'rest': 1.0, 'move': 0.5}
INT_KEYS = ('ctrl', 'score', 'keep_tau', 'keep', 'supp_by', 'rank', 'anc', 'hv', 'ptype', 'nms_m',
            'anchor_logit', 'tip_logit', 'support', 'centreline')


@lru_cache(None)
def basis(n):
    import sys
    sys.path.insert(0, str(Path('$CAMPAIGN/ours_hc/fused/ssl/code')))
    from net import bspline_basis
    return bspline_basis(n).astype(np.float64)


def curves(frame, n=100):
    """All 64 proposals of a frame as (64, n, 2) polylines."""
    return np.einsum('pm,kmc->kpc', basis(n), frame['ctrl'].astype(np.float64))


def _internals(path):
    if not Path(path).exists():
        return None
    z = np.load(path)
    uid = [str(u) for u in z['uid']]
    return {u: k for k, u in enumerate(uid)}, {k: z[k] for k in INT_KEYS if k in z}


def _attach(frames, preds, ints, internals):
    for f in frames:
        f['polys'] = load_arms(preds[f['uid']])
        if internals and ints is not None:
            idx, arr = ints
            k = idx[f['uid']]
            for key, v in arr.items():
                f[key] = v[k]
    return frames


def pseudo_units(base='h9', internals=False, pseudo_dir='pseudo'):
    pdir = H / pseudo_dir
    rows = [json.loads(l) for l in open(pdir / 'labels.jsonl')]
    preds = json.load(open(CACHE / base / f'{pdir.name}_preds.json'))
    ints = _internals(CACHE / base / f'{pdir.name}_internals.npz') if internals else None
    seqs = {}
    for r in rows:
        seqs.setdefault(r['seq'], []).append(dict(uid=r['uid'], t=r['t'], time_s=r['time_s'], image=str(pdir / r['image']),
                                                  crop=r['crop'], _regime=r['regime']))
    for s in sorted(seqs):
        fr = sorted(seqs[s], key=lambda f: f['t'])
        dt = PSEUDO_DT[fr[0].pop('_regime')]
        for f in fr[1:]:
            f.pop('_regime')
        yield s, dict(kind='pseudo', name=s, dt=dt, base=base, n_frames=len(fr)), _attach(fr, preds, ints, internals)


def clip_units(base='h9', internals=False, clips=None):
    for c in clips or available_clips():
        p = CACHE / base / 'clips' / f'{c}.json'
        if not p.exists():
            continue
        preds = json.load(open(p))
        ints = _internals(CACHE / base / 'clips' / f'{c}_internals.npz') if internals else None
        fr = [dict(uid=f['uid'], t=k, time_s=f['time_s'], image=f['image_abs'], crop=f['crop']) for k, f in enumerate(clip_frames(c))]
        yield c, dict(kind='clip', name=c, dt=clip_cfg(c)['dt'], base=base, n_frames=len(fr)), _attach(fr, preds, ints, internals)


def iter_units(base='h9', sets=('pseudo', 'clips'), internals=False, pseudo_dir='pseudo', clips=None):
    if 'pseudo' in sets:
        yield from pseudo_units(base, internals, pseudo_dir)
    if 'clips' in sets:
        yield from clip_units(base, internals, clips)
