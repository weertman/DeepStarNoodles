#!/usr/bin/env python3
"""Geometric fidelity of traced arms, per annotated (GT) arm and per method.

Writes per-GT-arm tables (one parquet per split) and per-crop tp/fp/fn at several Chamfer tolerances.
Matching replicates deepstarnoodles.evaluate_decode.match_arms exactly (pred resampled every 2 px, symmetric
mean nearest-neighbour Chamfer against arms_gt, greedy closest first, one to one); the tolerance is varied.

    taskset -c 40-55 python compute_geometry.py
"""
import json, sys, os
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd

sys.path.insert(0, '$DSN_REPO/CORE')
from deepstarnoodles.dataset import _resample_polyline  # noqa: E402
from deepstarnoodles.evaluate_decode import chamfer, match_arms, endpoint_errors, orientation_correct  # noqa: E402

ROOT = Path('$CAMPAIGN')
OUT = ROOT / 'analysis' / 'geometric_fidelity'
METHODS = ['ours', 'keypoint_rcnn', 'yolo_pose', 'sleap', 'dlc', 'armseg', 'classical']
TOLS = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]
COV_PX = 3.0      # coverage / on-GT radius
REACH_PX = 5.0    # tip / base reach radius
CURV_STEP = 2.0   # resampling spacing for curvature
CURV_H = 4        # chord half-window in samples (4 x 2 px = 8 px chords)


def pred_path(m, split):
    if m == 'ours':
        return ROOT / 'anchor' / f'ours_{split}.json'
    return ROOT / 'methods' / m / 'final' / f'{split}_preds_base.json'


def labels_path(split):
    return ROOT / ('test_locked/test.jsonl' if split == 'test' else 'data/val.jsonl')


def arclen(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0


def pt2poly(P, Q):
    """Exact distance from each point of P to the polyline Q (segments)."""
    P = np.asarray(P, np.float64); Q = np.asarray(Q, np.float64)
    if len(Q) < 2:
        return np.linalg.norm(P[:, None] - Q[None], axis=-1).min(1)
    A = Q[:-1]; AB = Q[1:] - A
    den = np.maximum((AB ** 2).sum(1), 1e-12)
    AP = P[:, None, :] - A[None]
    t = np.clip((AP * AB[None]).sum(-1) / den[None], 0, 1)
    proj = A[None] + t[..., None] * AB[None]
    return np.sqrt(((P[:, None, :] - proj) ** 2).sum(-1)).min(1)


def greedy(C, tol):
    """Same rule as match_arms, from a precomputed Chamfer matrix (rows pred, cols gt)."""
    if C.size == 0:
        return []
    ii, jj = np.meshgrid(np.arange(C.shape[0]), np.arange(C.shape[1]), indexing='ij')
    order = sorted(zip(C.ravel().tolist(), ii.ravel().tolist(), jj.ravel().tolist()))
    ud, ug, out = set(), set(), []
    for c, i, j in order:
        if c > tol or i in ud or j in ug:
            continue
        out.append((i, j, c)); ud.add(i); ug.add(j)
    return out


def curvature(p, h=CURV_H):
    """Signed curvature (rad/px) at 2-px samples from (h x 2)-px chords; returns (samples, kappa, valid index)."""
    s = _resample_polyline(np.asarray(p, np.float32), CURV_STEP).astype(np.float64)
    n = len(s)
    if n < 2 * h + 1:
        return s, None, None
    k = np.arange(h, n - h)
    f = s[k + h] - s[k]; b = s[k] - s[k - h]
    th = np.arctan2(f[:, 1], f[:, 0]) - np.arctan2(b[:, 1], b[:, 0])
    th = (th + np.pi) % (2 * np.pi) - np.pi
    return s, th / (h * CURV_STEP), k


def arm_features(gts):
    """Per GT arm: length, touching/crossing other arms (outer 70% of both arms)."""
    outer = []
    for g in gts:
        cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))])
        outer.append(g[cum >= 0.3 * cum[-1]])
    feats = []
    for j, g in enumerate(gts):
        dmin = np.inf; cross = False
        for k, h in enumerate(gts):
            if k == j or len(outer[k]) < 2 or len(outer[j]) < 1:
                continue
            d = pt2poly(outer[j], outer[k]).min()
            dmin = min(dmin, d)
            if d < 1.0 and len(outer[j]) >= 2:
                cross = cross or seg_intersect(outer[j], outer[k])
        feats.append(dict(gt_len=arclen(g), touch_dist=float(dmin), crosses=bool(cross)))
    return feats


def seg_intersect(a, b):
    A = a[:-1][:, None]; B = a[1:][:, None]; C = b[:-1][None]; D = b[1:][None]
    def orient(p, q, r):
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])
    o1 = orient(A, B, C); o2 = orient(A, B, D); o3 = orient(C, D, A); o4 = orient(C, D, B)
    return bool(np.any((o1 * o2 < 0) & (o3 * o4 < 0)))


def pair_metrics(P, G, c):
    P = np.asarray(P, np.float64); G = np.asarray(G, np.float64)
    Pd = _resample_polyline(P.astype(np.float32), 1.0).astype(np.float64)
    Lp, Lg = arclen(P), arclen(G)
    d_g2p = pt2poly(G, P)          # GT 1-px samples to the predicted polyline
    d_p2g = pt2poly(Pd, G)         # predicted 1-px samples to the GT polyline
    b_ag, t_ag = endpoint_errors(P, G)
    oc = orientation_correct(P, G)
    b_aw = float(np.linalg.norm(P[0] - G[0])); t_aw = float(np.linalg.norm(P[-1] - G[-1]))
    tip_reach = float(pt2poly(G[-1:], P)[0]); base_reach = float(pt2poly(G[:1], P)[0])
    m = dict(chamfer=c, len_pred=Lp, len_ratio=Lp / max(Lg, 1e-6), len_abs_err=abs(Lp - Lg), len_signed_err=Lp - Lg,
             hausdorff=float(max(d_g2p.max(), d_p2g.max())), hd_gt2pred=float(d_g2p.max()), hd_pred2gt=float(d_p2g.max()),
             mean_g2p=float(d_g2p.mean()), mean_p2g=float(d_p2g.mean()),
             coverage3=float((d_g2p <= COV_PX).mean()), coverage2=float((d_g2p <= 2.0).mean()),
             coverage1=float((d_g2p <= 1.0).mean()),
             pred_on_gt3=float((d_p2g <= COV_PX).mean()),
             base_err_ag=b_ag, tip_err_ag=t_ag, orient_ok=float(oc), base_err_aw=b_aw, tip_err_aw=t_aw,
             tip_dist_to_trace=tip_reach, base_dist_to_trace=base_reach,
             tip_reach5=float(tip_reach <= REACH_PX), base_reach5=float(base_reach <= REACH_PX),
             tip_end5_aw=float(t_aw <= REACH_PX), base_end5_aw=float(b_aw <= REACH_PX),
             tip_end5_ag=float(t_ag <= REACH_PX), both_ends5_aw=float(t_aw <= REACH_PX and b_aw <= REACH_PX),
             tip_signed_ext=np.nan)
    # signed tip extension along the GT tip tangent: >0 overshoot past the tip, <0 stops short
    Po = P if oc else P[::-1]
    tang = G[-1] - G[max(0, len(G) - 9)]
    tang = tang / max(np.linalg.norm(tang), 1e-9)
    m['tip_signed_ext'] = float(np.dot(Po[-1] - G[-1], tang))
    # signed base offset along the GT base tangent: >0 trace starts distal to the GT base (short at base)
    btang = G[min(len(G) - 1, 8)] - G[0]
    btang = btang / max(np.linalg.norm(btang), 1e-9)
    m['base_signed_ext'] = float(np.dot(Po[0] - G[0], btang))
    # lateral error profile along the GT arm (normalised arc position, 10 bins)
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(G, axis=0), axis=1))]); u = cum / max(cum[-1], 1e-9)
    bins = np.minimum((u * 10).astype(int), 9)
    for b in range(10):
        sel = bins == b
        m[f'prof_d{b}'] = float(d_g2p[sel].mean()) if sel.any() else np.nan
        m[f'prof_c{b}'] = float((d_g2p[sel] <= COV_PX).mean()) if sel.any() else np.nan
    mid = (u >= 0.2) & (u <= 0.8)
    m['mid_lateral'] = float(d_g2p[mid].mean()) if mid.any() else np.nan
    m['mid_lateral_med'] = float(np.median(d_g2p[mid])) if mid.any() else np.nan
    m['mid_coverage2'] = float((d_g2p[mid] <= 2.0).mean()) if mid.any() else np.nan
    m['mid_hd'] = float(d_g2p[mid].max()) if mid.any() else np.nan
    m['distal_lateral'] = float(d_g2p[u > 0.8].mean()) if (u > 0.8).any() else np.nan
    m['prox_lateral'] = float(d_g2p[u < 0.2].mean()) if (u < 0.2).any() else np.nan
    # coarse curvature (16-px chords) error at covered GT samples
    m['curv16_mae'] = np.nan
    gs2, kg2, ig2 = curvature(G, 8); ps2, kp2, ip2 = curvature(Po, 8)
    if kg2 is not None and kp2 is not None:
        dd = np.linalg.norm(gs2[ig2][:, None] - ps2[ip2][None], axis=-1)
        jn = dd.argmin(1); ok = dd[np.arange(len(ig2)), jn] <= COV_PX
        if ok.sum() >= 3:
            m['curv16_mae'] = float(np.abs(kg2[ok] - kp2[jn[ok]]).mean())
    # curvature fidelity: orient pred to GT, compare curvature at GT samples covered within 3 px
    gs, kg, ig = curvature(G)
    ps, kp, ip = curvature(Po)
    m.update(curv_mae=np.nan, curv_rmse=np.nan, curv_corr=np.nan, tt_signed_err=np.nan, tt_abs_ratio=np.nan,
             tt_abs_err=np.nan, wiggle_ratio=np.nan, curv_n=0)
    if kg is not None and kp is not None:
        gpts = gs[ig]; ppts = ps[ip]
        dd = np.linalg.norm(gpts[:, None] - ppts[None], axis=-1)
        jn = dd.argmin(1); ok = dd[np.arange(len(gpts)), jn] <= COV_PX
        if ok.sum() >= 3:
            e = kg[ok] - kp[jn[ok]]
            m['curv_mae'] = float(np.abs(e).mean()); m['curv_rmse'] = float(np.sqrt((e ** 2).mean()))
            if kg[ok].std() > 1e-6 and kp[jn[ok]].std() > 1e-6:
                m['curv_corr'] = float(np.corrcoef(kg[ok], kp[jn[ok]])[0, 1])
            m['curv_n'] = int(ok.sum())
        # total turning (each turn is counted CURV_H times by the overlapping chord windows)
        ttg = kg.sum() * CURV_STEP; ttp = kp.sum() * CURV_STEP
        ttag = np.abs(kg).sum() * CURV_STEP; ttap = np.abs(kp).sum() * CURV_STEP
        m['tt_signed_err'] = float(abs(ttp - ttg)); m['tt_abs_err'] = float(abs(ttap - ttag))
        m['tt_abs_ratio'] = float(ttap / max(ttag, 1e-6))
        # wiggle: second difference of curvature (high-frequency bending), pred vs GT RMS
        if len(kg) > 3 and len(kp) > 3:
            m['wiggle_ratio'] = float(np.sqrt(np.mean(np.diff(kp) ** 2)) / max(np.sqrt(np.mean(np.diff(kg) ** 2)), 1e-9))
        m['tt_gt_abs'] = float(ttag)
    return m


def work(args):
    row, preds = args
    gts = [np.asarray(g, np.float32) for g in row['arms_gt']]
    feats = arm_features([g.astype(np.float64) for g in gts])
    arms = []
    for j, f in enumerate(feats):
        arms.append(dict(uid=row['uid'], group=row['split_group_id'], family=row['source_family'], gt_idx=j,
                         n_arms=len(gts), **f))
    counts = {}
    for m in METHODS:
        dec = [np.asarray(d, np.float32).reshape(-1, 2) for d in preds[m]]
        dec = [d for d in dec if len(d) >= 2]
        C = np.zeros((len(dec), len(gts)))
        for i, d in enumerate(dec):
            dd = _resample_polyline(d, spacing=2.0)
            for j, g in enumerate(gts):
                C[i, j] = chamfer(dd, g)
        for t in TOLS:
            mt = greedy(C, t)
            counts[(m, t)] = (len(mt), len(dec) - len(mt), len(gts) - len(mt))
            if t == 8.0:
                ref = match_arms(dec, gts, 8.0)  # sanity: identical to the scorer
                assert sorted((a, b) for a, b, _ in ref['matches']) == sorted((a, b) for a, b, _ in mt), row['uid']
                for i, j, c in mt:
                    pm = pair_metrics(dec[i], gts[j], c)
                    for k, v in pm.items():
                        arms[j][f'{m}__{k}'] = v
                # tighter-tolerance match flags per GT arm
        for t in TOLS:
            mt = greedy(C, t)
            for i, j, c in mt:
                arms[j][f'{m}__hit{t:g}'] = 1.0
        for a in arms:
            for t in TOLS:
                a.setdefault(f'{m}__hit{t:g}', 0.0)
        # nearest-prediction Chamfer per GT arm regardless of matching (for unmatched diagnostics)
    crop = dict(uid=row['uid'], group=row['split_group_id'], family=row['source_family'], n_gt=len(gts))
    for (m, t), (tp, fp, fn) in counts.items():
        crop[f'{m}__tp{t:g}'] = tp; crop[f'{m}__fp{t:g}'] = fp; crop[f'{m}__fn{t:g}'] = fn
    return arms, crop


def main():
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    for split in ['test', 'val']:
        rows = [json.loads(l) for l in open(labels_path(split))]
        P = {m: json.load(open(pred_path(m, split))) for m in METHODS}
        jobs = [(r, {m: P[m][r['uid']] for m in METHODS}) for r in rows]
        with Pool(16) as pool:
            res = pool.map(work, jobs, chunksize=4)
        arms = pd.DataFrame([a for ar, _ in res for a in ar])
        crops = pd.DataFrame([c for _, c in res])
        arms.to_parquet(OUT / f'arms_{split}.parquet'); crops.to_parquet(OUT / f'crops_{split}.parquet')
        for m in METHODS:
            tp, fp, fn = (crops[f'{m}__{k}8'].sum() for k in ('tp', 'fp', 'fn'))
            p = tp / (tp + fp); r = tp / (tp + fn)
            print(split, m, 'F1@8', round(2 * p * r / (p + r), 4), 'tp', tp, flush=True)


if __name__ == '__main__':
    main()
