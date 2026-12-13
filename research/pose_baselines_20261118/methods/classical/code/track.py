"""Alternative decomposition: radial ridge tracking from the disc (classical vessel-tracking style).

disc (from the disc probability) -> angular profile of the arm-centre probability just outside the disc ->
one seed per angular peak -> greedy ridge following outward with a turn limit, centreline snapping and an
occupancy mask so arms do not run into each other -> one polyline per seed, disc boundary -> tip.
"""
import numpy as np
import cv2
from scipy import ndimage as ndi

TDEFAULTS = dict(
    t_disc=0.5, blur=1.5, ring_in=1.0, ring_out=6.0, ring_scale=1.0, t_seed=0.35, min_sep_px=7.0,
    min_sep_deg=8.0, step=3.0, max_turn=35.0, turn_cost=0.002, snap=3, t_stop=0.3, gap_steps=2,
    occ_r=3, min_len=12.0, max_steps=300, disc_from="p", prom=0.0, rel_len=0.0,
)


def _disc(p_disc, t):
    H, W = p_disc.shape
    c = np.array([(H - 1) / 2, (W - 1) / 2])
    m = p_disc > t
    lab, n = ndi.label(m)
    if n:
        idx = range(1, n + 1)
        sizes = np.asarray(ndi.sum(m, lab, idx))
        com = np.array(ndi.center_of_mass(m, lab, idx)).reshape(-1, 2)
        d = np.linalg.norm(com - c, axis=1)
        k = int(np.argmax(sizes / (1.0 + (d / 64.0) ** 2)))
        if sizes[k] >= 20:
            disc = ndi.binary_fill_holes(lab == k + 1)
            cy, cx = ndi.center_of_mass(disc)
            return disc, np.array([cx, cy]), float(np.sqrt(disc.sum() / np.pi))
    yy, xx = np.mgrid[0:H, 0:W]
    w = p_disc * np.exp(-((yy - c[0]) ** 2 + (xx - c[1]) ** 2) / (2 * 80.0 ** 2))
    cy, cx = ((w * yy).sum() / w.sum(), (w * xx).sum() / w.sum()) if w.sum() > 1e-6 else c
    disc = (yy - cy) ** 2 + (xx - cx) ** 2 <= 8 ** 2
    return disc, np.array([cx, cy]), 8.0


def _sample(R, pts):
    # bilinear sampling, pts N x 2 (x, y); outside -> -1
    H, W = R.shape
    x, y = pts[:, 0], pts[:, 1]
    ok = (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)
    xc, yc = np.clip(x, 0, W - 1.001), np.clip(y, 0, H - 1.001)
    x0, y0 = np.floor(xc).astype(int), np.floor(yc).astype(int)
    fx, fy = xc - x0, yc - y0
    v = (R[y0, x0] * (1 - fx) * (1 - fy) + R[y0, x0 + 1] * fx * (1 - fy) +
         R[y0 + 1, x0] * (1 - fx) * fy + R[y0 + 1, x0 + 1] * fx * fy)
    return np.where(ok, v, -1.0)


def _boundary_radius(disc, c, ang):
    # distance from centre to disc boundary along each angle
    H, W = disc.shape
    rs = np.arange(0, max(H, W), 1.0)
    out = np.zeros(len(ang))
    for i, a in enumerate(ang):
        xs = np.clip(np.round(c[0] + rs * np.cos(a)).astype(int), 0, W - 1)
        ys = np.clip(np.round(c[1] + rs * np.sin(a)).astype(int), 0, H - 1)
        inside = disc[ys, xs]
        j = np.argmin(inside) if not inside.all() else len(rs) - 1
        out[i] = rs[j]
    return out


def track(p_tube, p_disc, **cfg):
    P = {**TDEFAULTS, **cfg}
    R = p_tube.astype(np.float32)
    if P["blur"] > 0:
        R = cv2.GaussianBlur(R, (0, 0), P["blur"])
    pd = cv2.GaussianBlur(p_disc.astype(np.float32), (0, 0), 1.0)
    disc, c, rd = _disc(pd, P["t_disc"])
    H, W = R.shape
    n_ang = 720
    ang = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    rb = _boundary_radius(disc, c, ang) * P["ring_scale"]
    # angular profile: max of R over a band just outside the disc boundary
    prof = np.full(n_ang, -1.0)
    for off in np.arange(P["ring_in"], P["ring_out"] + 0.1, 1.0):
        rr = rb + off
        pts = np.stack([c[0] + rr * np.cos(ang), c[1] + rr * np.sin(ang)], 1)
        prof = np.maximum(prof, _sample(R, pts))
    prof_s = np.convolve(np.r_[prof[-3:], prof, prof[:3]], np.ones(7) / 7, mode="valid")
    # peaks with min separation (in degrees and in arc px); optional prominence (circular)
    if P.get("prom", 0) > 0:
        from scipy.signal import find_peaks
        ext = np.r_[prof_s, prof_s, prof_s]
        pk, _ = find_peaks(ext, prominence=P["prom"])
        pk = pk[(pk >= n_ang) & (pk < 2 * n_ang)] - n_ang
        cand_ok = np.zeros(n_ang, bool); cand_ok[pk] = True
    else:
        cand_ok = np.ones(n_ang, bool)
    order = [i for i in np.argsort(-prof_s) if cand_ok[i]]
    taken = []
    for i in order:
        if prof_s[i] < P["t_seed"]:
            break
        ok = True
        for j in taken:
            dd = abs(i - j); dd = min(dd, n_ang - dd) * (360.0 / n_ang)
            arc = np.deg2rad(dd) * (rb[i] + P["ring_in"])
            if dd < P["min_sep_deg"] or arc < P["min_sep_px"]:
                ok = False; break
        if ok:
            # must be a local maximum
            taken.append(i)
    seeds = sorted(taken, key=lambda i: -prof_s[i])
    occ = np.zeros((H, W), np.uint8)
    turns = np.deg2rad(np.arange(-P["max_turn"], P["max_turn"] + 0.1, 5.0))
    polys = []
    seedv = []; seed_id = []; var_thr = []; seed_list = []
    for i in seeds:
        a = ang[i]
        u = np.array([np.cos(a), np.sin(a)])
        base = c + rb[i] * u
        p = c + (rb[i] + P["ring_in"]) * u
        d = u.copy()
        path = [base, p.copy()]
        vals = [1.0, 1.0]
        variants = P.get("variants") or []
        t_low = min([P["t_stop"]] + list(variants))
        last_good = 2
        miss = 0
        for _ in range(int(P["max_steps"])):
            ca, sa = np.cos(turns), np.sin(turns)
            dirs = np.stack([d[0] * ca - d[1] * sa, d[0] * sa + d[1] * ca], 1)
            cand = p[None] + P["step"] * dirs
            v = _sample(R, cand) - P["turn_cost"] * np.rad2deg(np.abs(turns))
            k = int(np.argmax(v))
            q = cand[k]
            # snap perpendicular to the ridge maximum
            if P["snap"] > 0:
                nrm = np.array([-dirs[k][1], dirs[k][0]])
                offs = np.arange(-P["snap"], P["snap"] + 0.1, 1.0)
                sp = q[None] + offs[:, None] * nrm[None]
                sv = _sample(R, sp)
                q = sp[int(np.argmax(sv))]
            val = float(_sample(R, q[None])[0])
            if val < 0:
                break
            xi, yi = int(round(q[0])), int(round(q[1]))
            if len(path) > 4 and ((occ[yi, xi] and not P.get("post_nms", 0)) or disc[yi, xi]):
                break
            if P.get("self_avoid", 1) and len(path) > 8:
                old = np.asarray(path[:-6])
                if np.min(np.sum((old - q) ** 2, 1)) < (P["step"] * 0.9) ** 2:
                    break
            nd = q - p
            nn = np.linalg.norm(nd)
            if nn < 1e-3:
                break
            d = 0.5 * d + 0.5 * nd / nn
            d /= np.linalg.norm(d)
            p = q
            path.append(q.copy()); vals.append(val)
            if val < t_low:
                miss += 1
                if miss > P["gap_steps"]:
                    break
            else:
                miss = 0
        full = np.array(path, np.float32)

        def _trunc(thr):
            lg, ms = 2, 0
            for j in range(2, len(vals)):
                if vals[j] < thr:
                    ms += 1
                    if ms > P["gap_steps"]:
                        break
                else:
                    ms = 0; lg = j + 1
            return lg
        last_good = _trunc(P["t_stop"])
        if variants:
            Lfull = None
            seen = set()
            vlist = []
            for thr in sorted(variants):
                lg = _trunc(thr)
                if lg in seen or lg < 2:
                    continue
                seen.add(lg)
                q = full[:lg]
                if float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum()) >= P["min_len"]:
                    vlist.append((thr, q))
            for thr, q in vlist:
                polys.append(q); seedv.append(float(prof_s[i])); seed_id.append(len(seed_list)); var_thr.append(thr)
            seed_list.append(i)
            main = full[:last_good]
            if len(main) >= 2:
                cv2.polylines(occ, [np.round(main).astype(np.int32)], False, 1, thickness=2 * int(P["occ_r"]) + 1)
            continue
        path = full[:last_good]
        if len(path) < 2:
            continue
        L = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        if L < P["min_len"]:
            continue
        if P.get("t_mean", 0) > 0 and float(np.mean(_sample(R, path))) < P["t_mean"]:
            continue
        cv2.polylines(occ, [np.round(path).astype(np.int32)], False, 1, thickness=2 * int(P["occ_r"]) + 1)
        polys.append(path)
        seedv.append(float(prof_s[i])); seed_id.append(len(seed_list)); var_thr.append(P["t_stop"]); seed_list.append(i)
    if P.get("post_nms", 0) and polys:
        # independent traces -> greedy non-maximum suppression by overlap fraction, best (sum of R) first
        sc = [float(_sample(R, q).sum()) for q in polys]
        order = np.argsort(sc)[::-1]
        acc = []; m = np.zeros((H, W), np.uint8)
        for k in order:
            q = polys[k]
            qi = np.clip(np.round(q).astype(int), 0, [W - 1, H - 1])
            frac = m[qi[:, 1], qi[:, 0]].mean()
            if frac > P.get("nms_frac", 0.5):
                continue
            if P.get("nms_trim", 1):
                # cut the trace where it first enters an accepted arm (after the base region)
                hit = np.nonzero(m[qi[:, 1], qi[:, 0]][3:])[0]
                if len(hit):
                    q = q[: hit[0] + 3]
                    if np.linalg.norm(np.diff(q, axis=0), axis=1).sum() < P["min_len"]:
                        continue
            acc.append(q)
            cv2.polylines(m, [np.round(q).astype(np.int32)], False, 1, thickness=2 * int(P["occ_r"]) + 1)
        polys = acc
    if P["rel_len"] > 0 and polys:
        Ls = np.array([np.linalg.norm(np.diff(q, axis=0), axis=1).sum() for q in polys])
        polys = [q for q, L in zip(polys, Ls) if L >= P["rel_len"] * np.median(Ls)]
    if P.get("return_meta"):
        return polys, dict(seed=seedv, seed_id=seed_id, var_thr=var_thr, R=R, pd=pd, disc=disc, c=c, rd=rd)
    return polys
