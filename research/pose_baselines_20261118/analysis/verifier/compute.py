"""Skeptical verifier: independent per-crop / per-matched-pair quantities for every method.

Writes features_<split>.pkl. Re-implements the scorer match (asserted against match_arms on every crop).
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, '$DSN_REPO/CORE')
from deepstarnoodles.evaluate_decode import match_arms, chamfer as core_chamfer
from deepstarnoodles.dataset import _resample_polyline

B = Path('$CAMPAIGN')
OUT = B / 'analysis' / 'verifier'
METHODS = ['ours', 'keypoint_rcnn', 'yolo_pose', 'sleap', 'dlc', 'armseg', 'classical']
TOLS = [2.0, 3.0, 5.0, 8.0]


def pred_path(m, split):
    if m == 'ours':
        return B / 'anchor' / f'ours_{split}.json'
    return B / 'methods' / m / 'final' / f'{split}_preds_base.json'


def labels(split):
    p = B / 'test_locked' / 'test.jsonl' if split == 'test' else B / 'data' / 'val.jsonl'
    return [json.loads(l) for l in open(p)]


def arclen(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0


def cham(a, b):
    ta, tb = cKDTree(a), cKDTree(b)
    return 0.5 * (tb.query(a)[0].mean() + ta.query(b)[0].mean())


def greedy(C, tol):
    if C.size == 0:
        return []
    order = np.argsort(C, axis=None, kind='stable')
    ud, ug, out = set(), set(), []
    for f in order:
        i, j = divmod(int(f), C.shape[1])
        c = C[i, j]
        if c > tol:
            break
        if i in ud or j in ug:
            continue
        out.append((i, j, float(c))); ud.add(i); ug.add(j)
    return out


def orient(P, G):
    direct = np.linalg.norm(P[0] - G[0]) + np.linalg.norm(P[-1] - G[-1])
    flip = np.linalg.norm(P[0] - G[-1]) + np.linalg.norm(P[-1] - G[0])
    return P[::-1].copy() if flip < direct else P


def tangent_at(Q, k, h):
    """unit chord direction of 1-px-resampled curve Q around index k, chord +-h samples (clipped)."""
    a, b = max(0, k - h), min(len(Q) - 1, k + h)
    v = Q[b] - Q[a]
    return np.arctan2(v[1], v[0])


def turn_at(Q, k, h):
    """signed turning (rad) between chord [k-h,k] and [k,k+h]; nan if not available."""
    if k - h < 0 or k + h > len(Q) - 1:
        return np.nan
    v1, v2 = Q[k] - Q[k - h], Q[k + h] - Q[k]
    return np.arctan2(v1[0] * v2[1] - v1[1] * v2[0], v1 @ v2)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def smooth(Q, sigma):
    if sigma <= 0 or len(Q) < 5:
        return Q
    return np.stack([gaussian_filter1d(Q[:, 0], sigma, mode='nearest'), gaussian_filter1d(Q[:, 1], sigma, mode='nearest')], 1)


def pair_metrics(P_raw, G):
    """P_raw: predicted polyline (method's native vertices); G: GT 1-px samples base->tip."""
    P = orient(P_raw, G)
    L = arclen(G)
    Pd = _resample_polyline(P.astype(np.float32), 0.5).astype(float)       # dense pred for distances
    P1 = _resample_polyline(P.astype(np.float32), 1.0).astype(float)       # 1-px pred for shape
    sG = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(G, axis=0), axis=1))])
    tP = cKDTree(Pd); tG = cKDTree(G)
    m = {}
    m['len_ratio'] = arclen(P) / L
    # mid-arm lateral error
    sel = (sG >= 0.2 * L) & (sG <= 0.8 * L)
    m['lat_mid'] = float(tP.query(G[sel])[0].mean()) if sel.any() else np.nan
    # base / tip signed offsets along the GT arc
    tb = G[min(5, len(G) - 1)] - G[0]; tb = tb / (np.linalg.norm(tb) + 1e-9)
    tt = G[-1] - G[max(0, len(G) - 6)]; tt = tt / (np.linalg.norm(tt) + 1e-9)
    _, kb = tG.query(P[0]); _, kt = tG.query(P[-1])
    m['base_off'] = float(sG[kb]) if kb > 0 else float(min(0.0, (P[0] - G[0]) @ tb))  # + = starts out along arm
    m['tip_off'] = float(sG[kt] - L) if kt < len(G) - 1 else float(max(0.0, (P[-1] - G[-1]) @ tt))  # - = short, + = overshoot
    m['base_err'] = float(np.linalg.norm(P[0] - G[0])); m['tip_err'] = float(np.linalg.norm(P[-1] - G[-1]))
    m['tip_reach5'] = float(tP.query(G[-1])[0] <= 5.0)
    m['base_reach5'] = float(tP.query(G[0])[0] <= 5.0)
    # shape at matched arc positions (GT positions 10..90%, pred position = nearest pred sample)
    for tag, sig in (('raw', 0), ('s4', 4)):
        Gs, Ps = smooth(G, sig), smooth(P1, sig)
        tPs = cKDTree(Ps)
        ks = [int(np.argmin(np.abs(sG - f * L))) for f in np.linspace(0.1, 0.9, 17)]
        for h in (4, 8):
            derr, kerr, kg_abs, kp_abs, dsig = [], [], [], [], []
            for k in ks:
                _, kp = tPs.query(Gs[k])
                dsig.append(wrap(tangent_at(Ps, kp, h) - tangent_at(Gs, k, h)))
                derr.append(abs(dsig[-1]))
                a, b = turn_at(Gs, k, h), turn_at(Ps, kp, h)
                if np.isfinite(a) and np.isfinite(b):
                    kerr.append(abs(a - b) / (2 * h) * 10); kg_abs.append(abs(a) / (2 * h) * 10); kp_abs.append(abs(b) / (2 * h) * 10)
            m[f'dir_err_{tag}_h{h}'] = float(np.degrees(np.mean(derr)))
            dsig = np.asarray(dsig); off = np.arctan2(np.sin(dsig).mean(), np.cos(dsig).mean())
            m[f'dir_err_rot_{tag}_h{h}'] = float(np.degrees(np.mean(np.abs(wrap(dsig - off)))))
            m[f'gt_abs_curv_{tag}_h{h}'] = float(np.degrees(np.mean(kg_abs))) if kg_abs else np.nan
            m[f'curv_err_{tag}_h{h}'] = float(np.degrees(np.mean(kerr))) if kerr else np.nan   # deg per 10 px
            m[f'curv_bias_{tag}_h{h}'] = float(np.degrees(np.mean(kp_abs) - np.mean(kg_abs))) if kerr else np.nan
        # net turning between 10% and 90% tangents (16-px chords)
        k1, k2 = ks[0], ks[-1]
        _, p1 = tPs.query(Gs[k1]); _, p2 = tPs.query(Gs[k2])
        ng = wrap(tangent_at(Gs, k2, 8) - tangent_at(Gs, k1, 8)); npd = wrap(tangent_at(Ps, p2, 8) - tangent_at(Ps, p1, 8))
        m[f'net_turn_err_{tag}'] = float(np.degrees(abs(wrap(ng - npd))))
    return m


def gt_attrs(gts):
    out = []
    for j, G in enumerate(gts):
        L = arclen(G)
        Gs = smooth(G, 4)
        tot = np.nansum([abs(turn_at(Gs, k, 8)) for k in range(8, len(Gs) - 8, 4)])
        # touching: another GT arm within 4 px, excluding first 15 px of each arm
        sG = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(G, axis=0), axis=1))])
        a = G[sG > 15]
        touch = False
        for jj, H in enumerate(gts):
            if jj == j or len(a) == 0:
                continue
            sH = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(H, axis=0), axis=1))])
            b = H[sH > 15]
            if len(b) and cKDTree(b).query(a)[0].min() <= 4.0:
                touch = True; break
        out.append(dict(L=L, curl=float(np.degrees(tot)), touch=touch))
    return out


def run(split):
    rows = labels(split)
    preds = {m: json.load(open(pred_path(m, split))) for m in METHODS}
    crops = []
    for r in rows:
        gts = [np.asarray(g, float) for g in r['arms_gt']]
        crop = dict(uid=r['uid'], group=r['split_group_id'], n_gt=len(gts), gt=gt_attrs(gts), m={})
        for m in METHODS:
            dec = [np.asarray(d, float).reshape(-1, 2) for d in preds[m][r['uid']]]
            dec = [d for d in dec if len(d) >= 2]
            dd = [_resample_polyline(d.astype(np.float32), 2.0).astype(float) for d in dec]
            C = np.array([[cham(a, g) for g in gts] for a in dd]).reshape(len(dd), len(gts))
            ref = match_arms([d.astype(np.float32) for d in dec], [g.astype(np.float32) for g in gts], 8.0)
            mine = greedy(C, 8.0)
            assert len(ref['matches']) == len(mine), (r['uid'], m)
            assert sorted((i, j) for i, j, _ in ref['matches']) == sorted((i, j) for i, j, _ in mine), (r['uid'], m)
            # pred-pred chamfer (near duplicates)
            D = np.full((len(dd), len(dd)), np.inf)
            for i in range(len(dd)):
                for k in range(i + 1, len(dd)):
                    D[i, k] = D[k, i] = cham(dd[i], dd[k])
            lens = [arclen(d) for d in dec]
            # GT-free dedup: keep longest first, drop any within 8 px chamfer of a kept arm
            keep = []
            for i in np.argsort(lens)[::-1]:
                if all(D[i, k] > 8.0 for k in keep):
                    keep.append(int(i))
            Ck = C[keep] if len(keep) else np.zeros((0, len(gts)))
            ent = dict(n_pred=len(dec), lens=lens,
                       tol={t: [(i, j) for i, j, _ in greedy(C, t)] for t in TOLS},
                       dup_pairs=int(np.sum(np.triu(D <= 8.0, 1))), n_dedup=len(keep), tp_dedup=len(greedy(Ck, 8.0)),
                       pairs={})
            for i, j, c in mine:
                pm = pair_metrics(dec[i], gts[j]); pm['chamfer'] = c
                ent['pairs'][j] = pm
            # FP that is a near duplicate of a matched prediction
            matched_i = {i for i, _, _ in mine}
            ent['fp_dup'] = sum(1 for i in range(len(dec)) if i not in matched_i and any(D[i, k] <= 8.0 for k in matched_i))
            crop['m'][m] = ent
        crops.append(crop)
    pickle.dump(crops, open(OUT / f'features_{split}.pkl', 'wb'))
    print(split, len(crops), 'done')


if __name__ == '__main__':
    run(sys.argv[1])
