"""The temporal_baseline linker (ICP + Hungarian on symmetric Chamfer, gate 16 crop px, rigid refit, relink, event
classes appear/vanish/split/merge/jump), imported read-only from ../../temporal_baseline/temporal.py, with the one
change that transition() also returns the rigid transform (R, t: frame t -> t+1, source px) and the partner of each
split/merge. Logic is otherwise identical (checked: same event counts as results/events_h9_all.json)."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path('$CAMPAIGN')
sys.path.insert(0, str(ROOT / 'ours_hc' / 'temporal_baseline'))
import temporal as T                                         # noqa: E402  (read-only import)
from common_copy import load_arms, resample, chamfer, arc_length   # noqa: E402

GATE, JUMP_TIP = T.GATE, T.JUMP_TIP
CLIPS = T.CLIPS
icp, hung, rigid_from_links, one_sided, to_src = T.icp, T.hung, T.rigid_from_links, T.one_sided, T.to_src


def frames(clip):
    fr = [json.loads(l) for l in open(ROOT / 'viz/clips' / clip / 'frames.jsonl')]
    return [f for f in fr if f['detected']]


def transitions(clip, fr):
    dt = CLIPS[clip]['dt']; times = np.array([f['time_s'] for f in fr])
    return [t for t in range(len(fr) - 1) if abs(times[t + 1] - times[t] - dt) < 1e-6]


def src_arms(polys, crop):
    return [resample(to_src(a, crop), 2.0) for a in load_arms(polys)]


def transition(args):
    """temporal.transition + R, t."""
    A, B, side = args
    sc = side / 512.0
    g = GATE * sc
    out = {'nA': len(A), 'nB': len(B), 'links': [], 'tip': [], 'base': [], 'dlen': [], 'ch': [], 'events': [],
           'R': np.eye(2), 't': np.zeros(2)}
    if not A or not B:
        out['events'] = [dict(kind='vanish', a=i, b=None, sev=arc_length(A[i])) for i in range(len(A))] + \
                        [dict(kind='appear', a=None, b=j, sev=arc_length(B[j])) for j in range(len(B))]
        return out
    R, t = icp(np.concatenate(A), np.concatenate(B))
    L, _ = hung([a @ R.T + t for a in A], B, g)
    for _ in range(2):
        if not L:
            break
        rt = rigid_from_links(A, B, L)
        if rt is None:
            break
        R, t = rt
        L, _ = hung([a @ R.T + t for a in A], B, g)
    Ar = [a @ R.T + t for a in A]
    out['R'], out['t'] = R, t
    out['links'] = L
    for i, j in L:
        out['tip'].append(float(np.linalg.norm(Ar[i][-1] - B[j][-1])))
        out['base'].append(float(np.linalg.norm(Ar[i][0] - B[j][0])))
        out['dlen'].append(abs(arc_length(A[i]) - arc_length(B[j])))
        out['ch'].append(chamfer(Ar[i], B[j]))
        if out['tip'][-1] > JUMP_TIP * sc:
            out['events'].append(dict(kind='jump', a=i, b=j, sev=out['tip'][-1], linked=True))
    la = {i for i, _ in L}; lb = {j for _, j in L}
    ua = [i for i in range(len(A)) if i not in la]; ub = [j for j in range(len(B)) if j not in lb]
    jumped_a, jumped_b = set(), set()
    if ua and ub:
        Lj, Cj = hung([Ar[i] for i in ua], [B[j] for j in ub], 3 * g)
        for ii, jj in Lj:
            i, j = ua[ii], ub[jj]
            jumped_a.add(i); jumped_b.add(j)
            out['events'].append(dict(kind='jump', a=i, b=j, sev=float(np.linalg.norm(Ar[i][-1] - B[j][-1])),
                                      linked=False, ch=float(Cj[ii, jj])))
    for j in ub:
        if j in jumped_b:
            continue
        d = [one_sided(B[j], Ar[i]) for i in range(len(A))]
        i = int(np.argmin(d))
        kind = 'split' if (d[i] <= g and i in la) else 'appear'
        out['events'].append(dict(kind=kind, a=i if kind == 'split' else None, b=j, sev=arc_length(B[j]),
                                  near=float(d[i]), pb=dict(L).get(i) if kind == 'split' else None))
    for i in ua:
        if i in jumped_a:
            continue
        d = [one_sided(Ar[i], B[j]) for j in range(len(B))]
        j = int(np.argmin(d))
        kind = 'merge' if (d[j] <= g and j in lb) else 'vanish'
        out['events'].append(dict(kind=kind, a=i, b=j if kind == 'merge' else None, sev=arc_length(A[i]),
                                  near=float(d[j]), pa={b_: a_ for a_, b_ in L}.get(j) if kind == 'merge' else None))
    return out


KINDS = ['appear', 'vanish', 'split', 'merge', 'jump']


def stats(arms, trans, recs):
    """Clip-level stability numbers in the baseline's definitions."""
    n = np.array([len(x) for x in arms], float)
    dn = np.array([abs(n[t + 1] - n[t]) for t in trans])
    armf = np.array([(r['nA'] + r['nB']) / 2 for r in recs]).sum()
    kc = {k: sum(e['kind'] == k for r in recs for e in r['events']) for k in KINDS}
    unl = sum((r['nA'] - len(r['links'])) + (r['nB'] - len(r['links'])) for r in recs)
    tips = np.concatenate([r['tip'] for r in recs] or [[]])
    d = {'count_mean': float(n.mean()), 'count_absdiff': float(dn.mean()), 'count_change_frac': float((dn > 0).mean()),
         'unlinked_per100': float(100 * unl / armf), **{f'{k}_per100': float(100 * kc[k] / armf) for k in KINDS},
         'events_total': int(sum(kc.values())), 'tip_median_srcpx': float(np.median(tips)) if len(tips) else np.nan}
    return d, kc
