#!/usr/bin/env python3
"""Shape realism and arm-set analysis (frozen predictions; analysis only).

Per crop and method, computes additive features (numerators / denominators) and histograms, sums them per
split_group_id, and runs a paired group bootstrap (2,000 draws, seed 20261119) of (method - ours).

Outputs (next to this file): features_<split>.npz, results_<split>.json, results.json (test + val check).
"""
import json, sys, os
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, '$DSN_REPO/CORE')
from deepstarnoodles.evaluate_decode import match_arms, chamfer, _resample_polyline  # noqa: E402

ROOT = Path('$CAMPAIGN')
OUT = Path(__file__).resolve().parent
METHODS = ['ours', 'keypoint_rcnn', 'yolo_pose', 'dlc', 'sleap', 'armseg', 'classical']
TOL = 8.0
KINK = 30.0
STEP = 4.0
BINS = np.arange(0.0, 180.0001, 0.25)  # turning-angle histogram (deg per 4-px step)
NB = len(BINS) - 1


def pred_path(m, split):
    if m == 'ours':
        return ROOT / 'anchor' / f'ours_{split}.json'
    return ROOT / 'methods' / m / 'final' / f'{split}_preds_base.json'


def labels_path(split):
    return ROOT / ('test_locked/test.jsonl' if split == 'test' else 'data/val.jsonl')


# ---------------------------------------------------------------- geometry helpers
def dedupe(p):
    p = np.asarray(p, np.float64).reshape(-1, 2)
    if len(p) < 2:
        return p
    keep = np.concatenate([[True], np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6])
    return p[keep]


def arclen(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0


def uniform(p, n_seg=None, step=STEP):
    """Resample to equal arc-length spacing (n_seg segments; default round(L/step)), endpoints kept."""
    p = dedupe(p)
    if len(p) < 2:
        return p
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    L = cum[-1]
    if n_seg is None:
        n_seg = max(1, int(round(L / step)))
    s = np.linspace(0.0, L, n_seg + 1)
    x = np.interp(s, cum, p[:, 0]); y = np.interp(s, cum, p[:, 1])
    return np.stack([x, y], 1)


def chaikin(p, it=2):
    p = np.asarray(p, np.float64)
    if len(p) < 3:
        return p
    for _ in range(it):
        a, b = p[:-1], p[1:]
        q = np.empty((2 * len(a), 2))
        q[0::2] = 0.75 * a + 0.25 * b
        q[1::2] = 0.25 * a + 0.75 * b
        p = np.concatenate([p[:1], q, p[-1:]])
    return p


def turning(p):
    """Unsigned turning angles (deg) at interior vertices."""
    if len(p) < 3:
        return np.zeros(0)
    v = np.diff(p, axis=0)
    a, b = v[:-1], v[1:]
    cr = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    dt = (a * b).sum(1)
    return np.degrees(np.abs(np.arctan2(cr, dt)))


def reps(p):
    """Return dict of representation -> 4-px polyline."""
    p = dedupe(p)
    return {
        'R1': uniform(p),                               # as drawn, resampled every 4 px
        'R1c': uniform(chaikin(p, 2)),                  # own vertices Chaikin x2, then 4 px
        'R2': uniform(chaikin(uniform(p, n_seg=7), 2)),  # 8 equal-arc nodes, Chaikin x2, 4 px (common repr.)
    }


def headings(p, n=20):
    q = uniform(p, n_seg=n)
    v = np.diff(q, axis=0)
    return np.arctan2(v[:, 1], v[:, 0])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def signed_turning(p):
    if len(p) < 3:
        return np.zeros(0)
    v = np.diff(p, axis=0)
    a, b = v[:-1], v[1:]
    return np.degrees(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)))


def wiggles(p):
    """Inflections (sign changes of signed turning, both |angle| > 2 deg) on a 4-px polyline."""
    t = signed_turning(p)
    t = t[np.abs(t) > 2.0]
    return float((np.sign(t[1:]) != np.sign(t[:-1])).sum()) if len(t) > 1 else 0.0


def gt_curl(g):
    """Coarse total absolute turning (deg) of an arm: R2 representation (jitter-robust)."""
    return float(turning(reps(g)['R2']).sum())


def hist(a):
    return np.histogram(np.clip(a, 0, 179.999), bins=BINS)[0].astype(np.float64)


def seg_cross_points(A, B):
    """All proper intersections between polylines A and B: list of (sA, sB, x, y) with arc positions."""
    a0, a1 = A[:-1], A[1:]; b0, b1 = B[:-1], B[1:]
    r = (a1 - a0)[:, None, :]; s = (b1 - b0)[None, :, :]
    q = b0[None, :, :] - a0[:, None, :]
    rxs = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
    qxr = q[..., 0] * r[..., 1] - q[..., 1] * r[..., 0]
    qxs = q[..., 0] * s[..., 1] - q[..., 1] * s[..., 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = qxs / rxs; u = qxr / rxs
    ok = (np.abs(rxs) > 1e-9) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    if not ok.any():
        return []
    ia, ib = np.nonzero(ok)
    cumA = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))])
    cumB = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(B, axis=0), axis=1))])
    tt = t[ia, ib]; uu = u[ia, ib]
    sA = cumA[ia] + tt * (cumA[ia + 1] - cumA[ia])
    sB = cumB[ib] + uu * (cumB[ib + 1] - cumB[ib])
    P = a0[ia] + tt[:, None] * (a1[ia] - a0[ia])
    return list(zip(sA, sB, P[:, 0], P[:, 1], np.full(len(sA), cumA[-1]), np.full(len(sA), cumB[-1])))


def crosses(A, B, c, rdisc):
    """True if A and B cross at a point >= 8 px (arc) from every end of both and outside the GT disc."""
    for sA, sB, x, y, LA, LB in seg_cross_points(A, B):
        if min(sA, LA - sA, sB, LB - sB) < TOL:
            continue
        if np.hypot(x - c[0], y - c[1]) < rdisc:
            continue
        return True
    return False


# ---------------------------------------------------------------- per-crop features
SCALARS = []  # filled lazily


def crop_features(row, dec_raw, short_thr, qthr, cthr):
    F = defaultdict(float)
    H = {}
    gt = [np.asarray(g, np.float64) for g in row['arms_gt']]
    dec = [np.asarray(d, np.float64).reshape(-1, 2) for d in dec_raw]
    dec = [d for d in dec if len(d) >= 2]
    m = match_arms([d.astype(np.float32) for d in dec], [g.astype(np.float32) for g in gt], TOL)
    match_d2g = {i: (j, c) for i, j, c in m['matches']}
    match_g2d = {j: (i, c) for i, j, c in m['matches']}
    nG, nD = len(gt), len(dec)
    F['crops'] = 1; F['n_gt'] = nG; F['n_pred'] = nD; F['tp'] = m['tp']; F['fp'] = m['fp']; F['fn'] = m['fn']
    F['count_exact'] = float(nD == nG); F['count_abs'] = abs(nD - nG); F['count_signed'] = nD - nG
    F['count_over'] = float(nD > nG); F['count_under'] = float(nD < nG)

    # ---------------- shape: all predicted arms, three representations + native
    dr = [reps(d) for d in dec]
    gr = [reps(g) for g in gt]
    for R in ('R1', 'R1c', 'R2'):
        allang = []
        for k, d in enumerate(dr):
            a = turning(d[R]); allang.append(a)
            F[f'{R}_ang'] += len(a); F[f'{R}_kink'] += (a > KINK).sum(); F[f'{R}_kink15'] += (a > 15).sum()
            F[f'{R}_turnsum'] += a.sum()
            F[f'{R}_arms'] += 1; F[f'{R}_kinkyarm'] += float((a > KINK).any())
        H[f'{R}_all'] = hist(np.concatenate(allang)) if allang else np.zeros(NB)
        gang = [turning(g[R]) for g in gr]
        H[f'{R}_gtall'] = hist(np.concatenate(gang)) if gang else np.zeros(NB)
        for a in gang:
            F[f'gt_{R}_ang'] += len(a); F[f'gt_{R}_kink'] += (a > KINK).sum(); F[f'gt_{R}_kink15'] += (a > 15).sum()
            F[f'gt_{R}_arms'] += 1; F[f'gt_{R}_kinkyarm'] += float((a > KINK).any())
    for d in dec:
        dd = dedupe(d)
        a = turning(dd)
        F['nat_ang'] += len(a); F['nat_kink'] += (a > KINK).sum()
        sp = np.linalg.norm(np.diff(dd, axis=0), axis=1)
        F['nat_seg'] += len(sp); F['nat_seglen'] += sp.sum(); F['nat_verts'] += len(dd); F['nat_arms'] += 1
        F['pred_len'] += arclen(dd)

    # ---------------- matched-pair geometry
    per_gt = {}  # gt index -> vector of per-arm metrics (for common-arm analysis)
    mh = {f'{R}_{w}': np.zeros(NB) for R in ('R1', 'R1c', 'R2') for w in ('mpred', 'mgt')}
    for i, (j, c) in match_d2g.items():
        vec = {}
        for R in ('R1', 'R1c', 'R2'):
            ap = turning(dr[i][R]); ag = turning(gr[j][R])
            mh[f'{R}_mpred'] += hist(ap); mh[f'{R}_mgt'] += hist(ag)
            rp = ap.mean() if len(ap) else 0.0; rg = ag.mean() if len(ag) else 0.0
            vec[f'{R}_kink'] = float((ap > KINK).sum()); vec[f'{R}_ang'] = float(len(ap))
            vec[f'{R}_gtkink'] = float((ag > KINK).sum()); vec[f'{R}_gtang'] = float(len(ag))
            vec[f'{R}_kinkyarm'] = float((ap > KINK).any())
            vec[f'{R}_rate'] = rp; vec[f'{R}_rate_err'] = rp - rg; vec[f'{R}_rate_abserr'] = abs(rp - rg)
            # per-arm 1-D Wasserstein between the arm's turning angles and its GT arm's turning angles
            if len(ap) and len(ag):
                qs = np.linspace(0, 1, 51)
                vec[f'{R}_armW1'] = float(np.mean(np.abs(np.quantile(ap, qs) - np.quantile(ag, qs))))
            else:
                vec[f'{R}_armW1'] = 0.0
        dd, gg = dedupe(dec[i]), gt[j]
        Lp, Lg = arclen(dd), arclen(gg)
        tp_ = Lp / max(np.linalg.norm(dd[-1] - dd[0]), 1e-6); tg_ = Lg / max(np.linalg.norm(gg[-1] - gg[0]), 1e-6)
        vec['tort_abserr'] = abs(min(tp_, 5) - min(tg_, 5)); vec['tort_err'] = min(tp_, 5) - min(tg_, 5)
        vec['len_ratio_abslog'] = abs(np.log(max(Lp, 1) / max(Lg, 1)))
        vec['chamfer'] = c
        # declared base = first vertex. base error with declared orientation, and orientation correctness
        db = np.linalg.norm(dd[0] - gg[0]); dt = np.linalg.norm(dd[-1] - gg[-1])
        fb = np.linalg.norm(dd[0] - gg[-1]); ft = np.linalg.norm(dd[-1] - gg[0])
        vec['orient_ok'] = float(db + dt <= fb + ft)
        vec['base_err_declared'] = float(db)
        vec['base_err_free'] = float(min(db, ft)) if db + dt <= fb + ft else float(ft)
        # jitter-robust shape: heading profile at 20 equal-arc segments, pred oriented to GT
        do = dd if vec['orient_ok'] else dd[::-1]
        dh = wrap(headings(do) - headings(gg))
        vec['heading_err'] = float(np.degrees(np.abs(dh).mean()))
        mu = np.arctan2(np.sin(dh).mean(), np.cos(dh).mean())
        vec['bend_err'] = float(np.degrees(np.abs(wrap(dh - mu)).mean()))   # rotation removed
        vec['net_turn_err'] = float(abs(signed_turning(dr[i]['R2']).sum() * (1 if vec['orient_ok'] else -1)
                                        - signed_turning(gr[j]['R2']).sum()))
        vec['tip_err'] = float(np.linalg.norm(do[-1] - gg[-1]))
        vec['len_logratio'] = float(np.log(max(Lp, 1) / max(Lg, 1)))
        vec['wiggle'] = wiggles(dr[i]['R1']); vec['gt_wiggle'] = wiggles(gr[j]['R1'])
        vec['len_pred'] = Lp; vec['len_gt'] = Lg
        vec['n'] = 1.0
        per_gt[j] = vec
        for k, v in vec.items():
            F['m_' + k] += v
    H.update(mh)

    # ---------------- arm-set error taxonomy
    P2 = [_resample_polyline(d.astype(np.float32), spacing=2.0).astype(np.float64) for d in dec]
    G = gt
    gb = np.array([g[0] for g in G]) if nG else np.zeros((0, 2))
    c_gt = gb.mean(0) if nG else np.array([256.0, 256.0])
    rb = np.linalg.norm(gb - c_gt, axis=1) if nG else np.zeros(0)
    r_disc = (float(np.median(rb)) + TOL) if nG else TOL
    if nG:
        allg = np.concatenate(G).astype(np.float32)
        hull = cv2.convexHull(allg.reshape(-1, 1, 2))
    near = np.zeros((nD, nG)); cov = np.zeros((nD, nG)); share = np.zeros((nD, nG))
    for i, p in enumerate(P2):
        if not nG:
            break
        dist_to = np.stack([np.sqrt(((p[:, None] - g[None]) ** 2).sum(-1)).min(1) for g in G], 1)  # (np, nG)
        near[i] = (dist_to <= TOL).mean(0)
        for j, g in enumerate(G):
            dg = np.sqrt(((g[:, None] - p[None]) ** 2).sum(-1)).min(1)
            cov[i, j] = (dg <= TOL).mean()
        # share of pred points (outside the disc) whose nearest GT arm is j, within 8 px
        outside = np.linalg.norm(p - c_gt, axis=1) >= r_disc
        nn = dist_to.argmin(1); nd = dist_to.min(1)
        denom = max(outside.sum(), 1)
        for j in range(nG):
            share[i, j] = ((nn == j) & (nd <= TOL) & outside).sum() / denom
        F['_dummy'] = 0
    merged = np.zeros(nD, bool)
    for i in range(nD):
        if nG >= 2:
            s = np.sort(share[i])[::-1]
            js = np.argsort(share[i])[::-1]
            merged[i] = s[1] >= 0.2 and cov[i, js[0]] >= 0.2 and cov[i, js[1]] >= 0.2
    F['merged_any'] = merged.sum()
    host = near.argmax(1) if nG else np.zeros(nD, int)
    fp_cat = defaultdict(float)
    for i in range(nD):
        if i in match_d2g:
            continue
        if not nG:
            fp_cat['spur_out'] += 1; continue
        j = host[i]
        if merged[i]:
            fp_cat['merged'] += 1
        elif near[i, j] >= 0.8 and cov[i, j] >= 0.5 and j in match_g2d:
            fp_cat['duplicate'] += 1
        elif near[i, j] >= 0.8 and cov[i, j] < 0.5:
            fp_cat['fragment'] += 1
        elif near[i, j] >= 0.8:
            fp_cat['onarm_unmatched'] += 1   # on an arm, covers >= half of it, but fails the 8-px gate
        elif near[i, j] >= 0.3:
            fp_cat['partial'] += 1           # partly on an arm (overextended, drifted, wrong path)
        else:
            inside = np.mean([cv2.pointPolygonTest(hull, (float(x), float(y)), True) >= -TOL for x, y in P2[i]])
            fp_cat['spur_in' if inside >= 0.5 else 'spur_out'] += 1
    for k in ('merged', 'duplicate', 'fragment', 'onarm_unmatched', 'partial', 'spur_in', 'spur_out'):
        F['fp_' + k] = fp_cat[k]
    # GT-centric
    lens = np.array([arclen(g) for g in G])
    for j in range(nG):
        full_on = [(i) for i in range(nD) if near[i, j] >= 0.8 and cov[i, j] >= 0.5]
        F['gt_dup'] += float(len(full_on) >= 2)
        on_pieces = [i for i in range(nD) if near[i, j] >= 0.8]
        if j in match_g2d:
            pass
        else:
            pts = G[j]
            union = np.zeros(len(pts), bool)
            for i in on_pieces:
                union |= np.sqrt(((pts[:, None] - P2[i][None]) ** 2).sum(-1)).min(1) <= TOL
            best = max([cov[i, j] for i in range(nD)], default=0.0)
            if any(merged[i] and cov[i, j] >= 0.2 for i in range(nD)) or any(
                    (i in match_d2g) and cov[i, j] >= 0.5 for i in range(nD)):
                F['fn_merged'] += 1          # absorbed by a merged prediction or by one matched to another arm
            elif len(on_pieces) >= 2 and union.mean() >= 0.5:
                F['fn_split'] += 1
            elif any(near[i, j] >= 0.8 and cov[i, j] >= 0.5 for i in range(nD)):
                F['fn_onarm'] += 1           # an on-arm prediction covers >= half, but fails the 8-px gate
            elif best >= 0.3:
                F['fn_displaced'] += 1
            else:
                F['fn_missed'] += 1          # < 30 % of the arm within 8 px of any prediction
        L = lens[j]
        sh = L < short_thr
        F['short_n'] += sh; F['short_tp'] += sh and (j in match_g2d)
        if sh and j not in match_g2d:
            best = max([cov[i, j] for i in range(nD)], default=0.0)
            F['short_missed'] += float(best < 0.3)
        q = int(np.searchsorted(qthr, L))
        F[f'q{q}_n'] += 1; F[f'q{q}_tp'] += float(j in match_g2d)

    for j in range(nG):
        cq = int(np.searchsorted(cthr, gt_curl(G[j])))
        F[f'c{cq}_n'] += 1; F[f'c{cq}_tp'] += float(j in match_g2d)
        # long AND curled: top length quartile and top curl quartile (val thresholds)
        if lens[j] >= qthr[2] and cq == 3:
            F['longcurl_n'] += 1; F['longcurl_tp'] += float(j in match_g2d)
    for a in range(nD):
        for b in range(a + 1, nD):
            if chamfer(P2[a].astype(np.float32), P2[b].astype(np.float32)) <= TOL:
                F['pp_dup_pairs'] += 1
    for d in dr:
        F['all_wiggle'] += wiggles(d['R1']); F['all_len'] += arclen(d['R1'])
    for g in gr:
        F['gt_all_wiggle'] += wiggles(g['R1']); F['gt_all_len'] += arclen(g['R1'])

    # ---------------- crossings (4-px polylines, excluding 8 px at each end and the GT disc)
    D4 = [r['R1'] for r in dr]; G4 = [r['R1'] for r in gr]
    gcross = {}
    for a in range(nG):
        for b in range(a + 1, nG):
            gcross[(a, b)] = crosses(G4[a], G4[b], c_gt, r_disc)
    F['gt_cross_pairs'] = sum(gcross.values())
    pc_all = 0; pc_dist = 0
    pcross = {}
    for a in range(nD):
        for b in range(a + 1, nD):
            x = crosses(D4[a], D4[b], c_gt, r_disc)
            pcross[(a, b)] = x
            if x:
                pc_all += 1
                if chamfer(P2[a].astype(np.float32), P2[b].astype(np.float32)) > TOL:
                    pc_dist += 1
    F['pred_cross_pairs_all'] = pc_all; F['pred_cross_pairs'] = pc_dist
    gtx = F['gt_cross_pairs'] > 0
    F['crop_gt_nocross'] = float(not gtx); F['crop_gt_nocross_predcross'] = float((not gtx) and pc_dist > 0)
    F['crop_gt_cross'] = float(gtx); F['crop_gt_cross_prednone'] = float(gtx and pc_dist == 0)
    mi = sorted(match_d2g.items())
    for x in range(len(mi)):
        for y in range(x + 1, len(mi)):
            (i1, (j1, _)), (i2, (j2, _)) = mi[x], mi[y]
            pcx = pcross[(min(i1, i2), max(i1, i2))]
            gcx = gcross[(min(j1, j2), max(j1, j2))]
            F['mp_n'] += 1; F['mp_gtcross'] += gcx; F['mp_predcross'] += pcx
            F['mp_spur'] += float(pcx and not gcx); F['mp_missed'] += float(gcx and not pcx)
            F['mp_gtnocross'] += float(not gcx)

    # ---------------- bases and the central disc
    if nG:
        R_ok = float(rb.max()) + TOL
        for i, d in enumerate(dec):
            dd = dedupe(d)
            F['base_n'] += 1
            F['base_out'] += float(np.linalg.norm(dd[0] - c_gt) > R_ok)
            e = min(np.linalg.norm(dd[0] - c_gt), np.linalg.norm(dd[-1] - c_gt))
            F['base_out_free'] += float(e > R_ok)
            if i in match_d2g:
                F['mbase_n'] += 1; F['mbase_out'] += float(np.linalg.norm(dd[0] - c_gt) > R_ok)
    if nG >= 2 and nD >= 2:
        pb = np.array([dedupe(d)[0] for d in dec])
        s_gt = np.sqrt((rb ** 2).mean()); c_p = pb.mean(0); s_p = np.sqrt(((pb - c_p) ** 2).sum(1).mean())
        m_gt = np.median(np.linalg.norm(gb - np.median(gb, 0), axis=1))
        m_p = np.median(np.linalg.norm(pb - np.median(pb, 0), axis=1))
        F['disp_n'] = 1
        F['disp_logratio'] = np.log(max(s_p, 1) / max(s_gt, 1))
        F['disp_abslogratio'] = abs(F['disp_logratio'])
        F['disp_med_abslogratio'] = abs(np.log(max(m_p, 1) / max(m_gt, 1)))
        F['disp_med_logratio'] = np.log(max(m_p, 1) / max(m_gt, 1))
        F['disp_centroid_off'] = float(np.linalg.norm(np.median(pb, 0) - np.median(gb, 0)))
        F['disp_pred_rms'] = s_p; F['disp_gt_rms'] = s_gt
    F.pop('_dummy', None)
    return dict(F), H, per_gt


def run_method(args):
    m, split, short_thr, qthr, cthr = args
    rows = [json.loads(l) for l in open(labels_path(split))]
    pred = json.load(open(pred_path(m, split)))
    out = []
    for r in rows:
        out.append(crop_features(r, pred[r['uid']], short_thr, qthr, cthr))
    return m, out


def main():
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    vrows = [json.loads(l) for l in open(labels_path('val'))]
    vl = np.array([arclen(np.asarray(g)) for r in vrows for g in r['arms_gt']])
    qthr = np.quantile(vl, [0.25, 0.5, 0.75])   # GT arm-length quartiles from val, fixed for both splits
    short_thr = float(qthr[0])
    vc = np.array([gt_curl(np.asarray(g)) for r in vrows for g in r['arms_gt']])
    cthr = np.quantile(vc, [0.25, 0.5, 0.75])   # GT curl quartiles from val
    print('val GT curl quartiles (deg, R2 total |turning|)', cthr)
    print('val GT length quartiles', qthr)
    for split in ('test', 'val'):
        rows = [json.loads(l) for l in open(labels_path(split))]
        with Pool(14) as pool:
            res = dict(pool.map(run_method, [(m, split, short_thr, qthr, cthr) for m in METHODS]))
        keys = sorted(set(k for m in METHODS for F, _, _ in res[m] for k in F))
        hkeys = sorted(res['ours'][0][1].keys())
        save = {'groups': np.array([r['split_group_id'] for r in rows]), 'uids': np.array([r['uid'] for r in rows]),
                'fam': np.array([r['source_family'] for r in rows]), 'keys': np.array(keys), 'hkeys': np.array(hkeys),
                'qthr': qthr, 'cthr': cthr}
        for m in METHODS:
            save[f'F_{m}'] = np.array([[F.get(k, 0.0) for k in keys] for F, _, _ in res[m]])
            save[f'H_{m}'] = np.array([[H[k] for k in hkeys] for _, H, _ in res[m]])
        # common-arm features: per crop, for each method vs ours, sum over GT arms matched by both
        vkeys = sorted(next(iter(v for _, _, pg in res['ours'] for v in pg.values())).keys())
        save['vkeys'] = np.array(vkeys)
        for m in METHODS[1:]:
            Co = np.zeros((len(rows), len(vkeys))); Cm = np.zeros((len(rows), len(vkeys)))
            for c in range(len(rows)):
                po, pm = res['ours'][c][2], res[m][c][2]
                for j in set(po) & set(pm):
                    Co[c] += [po[j][k] for k in vkeys]; Cm[c] += [pm[j][k] for k in vkeys]
            save[f'Cours_{m}'] = Co; save[f'Cm_{m}'] = Cm
        np.savez_compressed(OUT / f'features_{split}.npz', **save)
        print('saved', split)


if __name__ == '__main__':
    main()
