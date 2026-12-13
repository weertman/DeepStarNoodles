"""Extras: (1) length deficit and flatness in absolute terms, (2) end-to-end fold asymmetry with a GT-free
orientation rule, (3) SLEAP anchor geometry (August mean-of-20-nodes centroid vs campaign node n4 of 8)."""
import json, pickle, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import norm

sys.path.insert(0, '$DSN_REPO/CORE')
from deepstarnoodles.dataset import _chaikin_smooth, _resample_polyline
from analyse import weights, summarise, BASE
from compute import labels, pred_path, METHODS, arclen

OUT = Path(__file__).resolve().parent
res = {}

# (1) absolute length deficit and flatness on ours' own matches, test
for split in ('test', 'val'):
    crops = pickle.load(open(OUT / f'features_{split}.pkl', 'rb'))
    r = {}
    for m in METHODS[:6]:
        dl, bo, to, kb, kg = [], [], [], [], []
        for c in crops:
            for j, pm in c['m'][m]['pairs'].items():
                dl.append((pm['len_ratio'] - 1) * c['gt'][j]['L']); bo.append(pm['base_off']); to.append(pm['tip_off'])
                if np.isfinite(pm['curv_bias_s4_h8']):
                    kb.append(pm['curv_bias_s4_h8']); kg.append(pm['gt_abs_curv_s4_h8'])
        r[m] = dict(mean_length_err_px=float(np.mean(dl)), mean_base_off=float(np.mean(bo)), mean_tip_off=float(np.mean(to)),
                    gt_abs_curv_16px_s4=float(np.mean(kg)), rel_curv_bias_16px_s4=float(np.mean(kb) / np.mean(kg)))
    res[f'length_and_flatness_{split}'] = r


# (2) fold asymmetry end-to-end; base = end of each polyline nearer the GT-free crop centre (256, 256)
def fold(polys):
    if not polys:
        return np.nan
    bases, tips = [], []
    for p in polys:
        p = np.asarray(p, float).reshape(-1, 2)
        if len(p) < 2:
            continue
        a, b = (p[0], p[-1]) if np.linalg.norm(p[0] - 256) <= np.linalg.norm(p[-1] - 256) else (p[-1], p[0])
        bases.append(a); tips.append(b)
    if not bases:
        return np.nan
    return float(np.linalg.norm(np.mean(bases, 0) - np.mean(tips, 0)))


for split in ('test', 'val'):
    rows = labels(split)
    preds = {m: json.load(open(pred_path(m, split))) for m in METHODS}
    groups = sorted({r['split_group_id'] for r in rows}); gi = {g: k for k, g in enumerate(groups)}
    G = len(groups)
    W = np.vstack([np.ones(G), weights(groups, np.random.default_rng(20261119))])
    num = {m: np.zeros(G) for m in METHODS}; den = np.zeros(G); cors = {m: ([], []) for m in METHODS}
    for r in rows:
        fg = fold([np.asarray(a, float)[[0, -1]] if False else a for a in r['arms_gt']])
        # GT uses its own known base (first vertex), not the centre rule
        gb = np.mean([a[0] for a in r['arms_gt']], 0); gt_ = np.mean([a[-1] for a in r['arms_gt']], 0)
        fg = float(np.linalg.norm(gb - gt_))
        vals = {m: fold(preds[m][r['uid']]) for m in METHODS}
        if not all(np.isfinite(list(vals.values()))):
            continue
        g = gi[r['split_group_id']]; den[g] += 1
        for m in METHODS:
            num[m][g] += abs(vals[m] - fg); cors[m][0].append(vals[m]); cors[m][1].append(fg)
    est = {m: (W @ num[m]) / (W @ den) for m in METHODS}
    res[f'fold_asym_MAE_{split}'] = {m: float(est[m][0]) for m in METHODS}
    res[f'fold_asym_r_{split}'] = {m: float(np.corrcoef(*cors[m])[0, 1]) for m in METHODS}
    res[f'fold_asym_vs_ours_{split}'] = {m: summarise(est[m][0] - est['ours'][0], est[m][1:] - est['ours'][1:]) for m in BASE}
    res[f'fold_asym_n_{split}'] = int(den.sum())

# (3) SLEAP anchor geometry on val GT arms
rows = labels('val')
d20, d4, near_other20, near_other4 = [], [], [], []
for r in rows:
    arms = [np.asarray(a, float) for a in r['arms_raw'] if len(a) >= 2]
    gts = [np.asarray(a, float) for a in r['arms_gt']]
    sc = 1.0  # arms_raw is already in 512-px crop coordinates (arms_raw[0][0] == arms_gt[0][0])
    trees = [cKDTree(g) for g in gts]
    for k, a in enumerate(arms):
        c = _resample_polyline(_chaikin_smooth((a * sc).astype(np.float32), 2), 1.0).astype(float)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
        def node(f):
            return c[int(np.argmin(np.abs(s - f * s[-1])))]
        n20 = np.mean([node(f) for f in np.linspace(0, 1, 20)], 0)
        n4 = node(4 / 7)
        if k < len(gts):
            own = trees[k]
            d20.append(own.query(n20)[0]); d4.append(own.query(n4)[0])
            others = [t.query(n20)[0] for i, t in enumerate(trees) if i != k]
            near_other20.append(bool(others) and min(others) < d20[-1])
            others4 = [t.query(n4)[0] for i, t in enumerate(trees) if i != k]
            near_other4.append(bool(others4) and min(others4) < d4[-1])
d20, d4 = np.array(d20), np.array(d4)
res['sleap_anchor_val'] = dict(arms=len(d20), mean20_median_px=float(np.median(d20)), mean20_frac_gt5px=float((d20 > 5).mean()),
                               mean20_frac_nearer_other_arm=float(np.mean(near_other20)),
                               n4of8_median_px=float(np.median(d4)), n4of8_frac_gt5px=float((d4 > 5).mean()),
                               n4of8_frac_nearer_other_arm=float(np.mean(near_other4)))
json.dump(res, open(OUT / 'extras.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
