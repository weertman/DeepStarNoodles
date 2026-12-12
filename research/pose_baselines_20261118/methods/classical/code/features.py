"""Hand-crafted per-pixel features (ilastik-style filter bank) and training labels.

No neural networks. Features: per-image normalised Lab channels, Gaussian smoothings, gradient magnitude,
Hessian eigenvalues (scale normalised), Laplacian of Gaussian, ridge-orientation-vs-radial alignment and
the radial distance from the crop centre (the central star is always centred).
"""
import numpy as np
import cv2

SIGMAS = (1.0, 2.0, 4.0, 8.0, 16.0)
ORIENT_SIGMAS = (2.0, 4.0, 8.0)


def _norm(ch):
    med = np.median(ch)
    q = np.percentile(ch, [5, 95])
    s = max(float(q[1] - q[0]), 1e-3)
    return ((ch - med) / s).astype(np.float32)


def _blur(x, s):
    k = int(2 * round(3 * s) + 1)
    return cv2.GaussianBlur(x, (k, k), s, borderType=cv2.BORDER_REFLECT)


def compute_features(img_rgb, scale=1.0, sigmas=SIGMAS, orient_sigmas=ORIENT_SIGMAS, extra=0):
    """img_rgb uint8 HxWx3 -> float32 HxWxF."""
    H, W = img_rgb.shape[:2]
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, A, Bc = (_norm(lab[..., i]) for i in range(3))
    feats = [L, A, Bc]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx, dy = xx - (W - 1) / 2, yy - (H - 1) / 2
    rad = np.sqrt(dx * dx + dy * dy) + 1e-3
    ux, uy = dx / rad, dy / rad
    feats.append(rad / (0.5 * W))
    for s0 in sigmas:
        s = s0 * scale
        gL = _blur(L, s)
        feats += [gL, _blur(A, s), _blur(Bc, s)]
        gx = cv2.Sobel(gL, cv2.CV_32F, 1, 0, ksize=3) / 8
        gy = cv2.Sobel(gL, cv2.CV_32F, 0, 1, ksize=3) / 8
        feats.append(np.sqrt(gx * gx + gy * gy) * s)
        hxx = cv2.Sobel(gL, cv2.CV_32F, 2, 0, ksize=3) / 4
        hyy = cv2.Sobel(gL, cv2.CV_32F, 0, 2, ksize=3) / 4
        hxy = cv2.Sobel(gL, cv2.CV_32F, 1, 1, ksize=3) / 4
        tr = hxx + hyy
        disc = np.sqrt((hxx - hyy) ** 2 + 4 * hxy * hxy)
        l1 = (tr + disc) / 2 * s * s
        l2 = (tr - disc) / 2 * s * s
        feats += [l1, l2, tr * s * s]
        if s0 in orient_sigmas:
            # eigenvector of the most negative eigenvalue (across-ridge direction for a bright ridge)
            theta = 0.5 * np.arctan2(2 * hxy, hxx - hyy)  # direction of largest eigenvalue
            ex, ey = np.cos(theta), np.sin(theta)
            # alignment of the l1-eigenvector with radial direction; along-ridge = perpendicular of across
            feats.append(np.abs(ex * ux + ey * uy).astype(np.float32))
    if extra:
        feats += extra_features(L, A, Bc, rad)
    if extra == 2 or extra >= 4:
        feats += extra_features2(L, A, Bc, rad)
    if extra >= 3:
        feats += gabor_features(L, ux, uy)
    return np.stack(feats, -1).astype(np.float32)


def gabor_features(L, ux, uy, lams=(8.0, 16.0, 32.0), n_or=6):
    """Round 3: Gabor energy (even+odd quadrature) on L at 3 wavelengths x 6 orientations: max and mean over
    orientations and the alignment of the strongest orientation's stripe direction with the radial direction."""
    out = []
    for lam in lams:
        sig = 0.5 * lam
        ks = int(2 * round(2.5 * sig) + 1)
        E = []
        for k in range(n_or):
            th = np.pi * k / n_or
            ke = cv2.getGaborKernel((ks, ks), sig, th, lam, 1.0, 0, ktype=cv2.CV_32F)
            ko = cv2.getGaborKernel((ks, ks), sig, th, lam, 1.0, np.pi / 2, ktype=cv2.CV_32F)
            ke -= ke.mean()
            re = cv2.filter2D(L, cv2.CV_32F, ke); ro = cv2.filter2D(L, cv2.CV_32F, ko)
            E.append(np.sqrt(re * re + ro * ro))
        E = np.stack(E, 0)
        am = E.argmax(0)
        th = np.pi * am / n_or   # cv2 theta = orientation of the normal to the stripes
        out += [E.max(0), E.mean(0), np.abs(np.cos(th) * ux + np.sin(th) * uy).astype(np.float32)]
    return [o.astype(np.float32) for o in out]


def extra_features(L, A, Bc, rad):
    """Texture and colour-context features: structure-tensor coherence/energy, local standard deviation,
    colour distance from the median colour of the crop centre (the central star)."""
    out = []
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3) / 8
    for s in (2.0, 4.0, 8.0, 16.0):
        jxx, jyy, jxy = _blur(gx * gx, s), _blur(gy * gy, s), _blur(gx * gy, s)
        tr = jxx + jyy
        dsc = np.sqrt((jxx - jyy) ** 2 + 4 * jxy * jxy)
        out += [(dsc / (tr + 1e-6)).astype(np.float32), np.log(tr + 1e-6).astype(np.float32)]
    for ch in (L, A, Bc):
        for s in (2.0, 4.0, 8.0, 16.0):
            m = _blur(ch, s)
            out.append(np.sqrt(np.maximum(_blur(ch * ch, s) - m * m, 0)).astype(np.float32))
    centre = rad < 40
    med = [float(np.median(ch[centre])) for ch in (L, A, Bc)]
    for s in (2.0, 8.0):
        d = [(_blur(ch, s) - m) for ch, m in zip((L, A, Bc), med)]
        out.append(np.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2).astype(np.float32))
        out.append(np.sqrt(d[1] ** 2 + d[2] ** 2).astype(np.float32))
    return out


def n_features():
    return 4 + len(SIGMAS) * 7 + len(ORIENT_SIGMAS)


def rasterize_labels(row, tube_r=3, band=10, H=512, W=512):
    """Labels: 0 background, 1 arm centre tube (<= tube_r px from an annotated arm), 2 disc
    (convex hull of arm bases), -1 unlabelled (between tube and band px, and inside ignore polygons)."""
    lab = np.zeros((H, W), np.int8)
    arms = [np.asarray(a, np.float32) for a in row["arms_raw"] if len(a) >= 2]
    near = np.zeros((H, W), np.uint8)
    tube = np.zeros((H, W), np.uint8)
    for a in arms:
        p = np.round(a).astype(np.int32)
        cv2.polylines(near, [p], False, 1, thickness=2 * band + 1)
        cv2.polylines(tube, [p], False, 1, thickness=2 * tube_r + 1)
    lab[near > 0] = -1
    lab[tube > 0] = 1
    if len(arms) >= 3:
        bases = np.array([a[0] for a in arms], np.float32)
        hull = cv2.convexHull(bases).astype(np.int32)
        disc = np.zeros((H, W), np.uint8)
        cv2.fillPoly(disc, [hull], 1)
        lab[disc > 0] = 2
    ign = np.zeros((H, W), np.uint8)
    for poly in row.get("ignore", []) or []:
        q = np.round(np.asarray(poly, np.float32).reshape(-1, 2)).astype(np.int32)
        if len(q) >= 3:
            cv2.fillPoly(ign, [q], 1)
    lab[ign > 0] = -1
    return lab


CTX_SIGMAS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
CTX_HESS = (1.0, 2.0, 4.0, 8.0)


def context_features(p_tube, p_disc):
    """Auto-context features from stage-1 probability maps (ilastik-style)."""
    H, W = p_tube.shape
    out = [p_tube, p_disc]
    for s in CTX_SIGMAS:
        out += [_blur(p_tube, s), _blur(p_disc, s)]
    for s in CTX_HESS:
        g = _blur(p_tube, s)
        hxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3) / 4
        hyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3) / 4
        hxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3) / 4
        tr = hxx + hyy
        dsc = np.sqrt((hxx - hyy) ** 2 + 4 * hxy * hxy)
        out += [(tr + dsc) / 2 * s * s, (tr - dsc) / 2 * s * s]
    # coordinates relative to the disc centre (probability-weighted, centre-biased)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    c = np.array([(H - 1) / 2, (W - 1) / 2])
    w = p_disc ** 2 * np.exp(-((yy - c[0]) ** 2 + (xx - c[1]) ** 2) / (2 * 100.0 ** 2))
    if w.sum() > 1e-3:
        cy, cx = (w * yy).sum() / w.sum(), (w * xx).sum() / w.sum()
        rd = np.sqrt(max((p_disc > 0.5).sum(), 1.0) / np.pi)
    else:
        cy, cx = c; rd = 10.0
    dx, dy = xx - cx, yy - cy
    rad = np.sqrt(dx * dx + dy * dy) + 1e-3
    out += [rad / (0.5 * W), rad / max(rd, 3.0), np.full_like(rad, rd / (0.5 * W))]
    # orientation of the p_tube ridge versus the radial direction from the disc centre
    for s in (2.0, 4.0):
        g = _blur(p_tube, s)
        hxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3); hyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3)
        hxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3)
        th = 0.5 * np.arctan2(2 * hxy, hxx - hyy)
        out.append(np.abs(np.cos(th) * dx / rad + np.sin(th) * dy / rad))
    return np.stack(out, -1).astype(np.float32)


def extra_features2(L, A, Bc, rad):
    """Ridge features of the 'central-star likeness' map (negative colour distance from the median colour of
    the crop centre): Hessian eigenvalues at 4 scales, and the distance itself at two more blur scales."""
    centre = rad < 40
    med = [float(np.median(ch[centre])) for ch in (L, A, Bc)]
    d = np.sqrt(sum((ch - m) ** 2 for ch, m in zip((L, A, Bc), med))).astype(np.float32)
    sim = -d
    out = []
    for s in (4.0, 16.0):
        out.append(_blur(d, s))
    for s in (2.0, 4.0, 8.0, 16.0):
        g = _blur(sim, s)
        hxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3) / 4
        hyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3) / 4
        hxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3) / 4
        tr = hxx + hyy
        dsc = np.sqrt((hxx - hyy) ** 2 + 4 * hxy * hxy)
        out += [((tr + dsc) / 2 * s * s).astype(np.float32), ((tr - dsc) / 2 * s * s).astype(np.float32)]
    return out


def geo_context(p_tube, p_disc):
    """Central-star membership context from the previous stage's maps (round 3):
    connectivity to the disc (grey-scale reconstruction = best max-min path value from the disc) on the raw and
    blurred tube map, geodesic cost from the decoder's disc centre (cost 1/(0.02+p)) normalised by the straight
    distance, radial distance / disc radius from that centre, and the angular arm-root profile (tube probability
    just outside the disc boundary in the pixel's direction)."""
    from skimage.morphology import reconstruction
    from skimage.graph import MCP_Geometric
    from track import _disc, _boundary_radius
    H, W = p_tube.shape
    pt = np.clip(p_tube.astype(np.float32), 0, 1)
    pdb = cv2.GaussianBlur(p_disc.astype(np.float32), (0, 0), 1.0)
    disc, c, rd = _disc(pdb, 0.5)
    out = []
    for s in (0.0, 2.0):
        m = _blur(pt, s) if s else pt
        m = np.maximum(m, disc.astype(np.float32))
        seed = np.where(disc, m, 0).astype(np.float32)
        out.append(reconstruction(seed, m, method="dilation").astype(np.float32))
    cost = 1.0 / (0.02 + pt); cost[disc] = 1e-3
    mcp = MCP_Geometric(cost)
    G, _ = mcp.find_costs([(int(np.clip(round(c[1]), 0, H - 1)), int(np.clip(round(c[0]), 0, W - 1)))])
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx, dy = xx - c[0], yy - c[1]
    rad = np.sqrt(dx * dx + dy * dy)
    G = G.astype(np.float32)
    out += [np.log1p(G), G / (rad + 5.0), rad / max(rd, 3.0)]
    n_ang = 360
    ang = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    rb = _boundary_radius(disc, c, ang)
    R = _blur(pt, 1.5)
    prof = np.full(n_ang, 0.0, np.float32)
    for off in range(1, 9):
        rr = rb + off
        xs = np.clip(np.round(c[0] + rr * np.cos(ang)).astype(int), 0, W - 1)
        ys = np.clip(np.round(c[1] + rr * np.sin(ang)).astype(int), 0, H - 1)
        prof = np.maximum(prof, R[ys, xs])
    phi = (np.arctan2(dy, dx) % (2 * np.pi)) / (2 * np.pi) * n_ang
    out.append(prof[np.clip(phi.astype(int), 0, n_ang - 1)])
    return np.stack(out, -1).astype(np.float32)


def sibling_context(maps):
    """Round 4 (stage 4): auto-context features from the stage-3 sibling maps (class tube prob, 1 - d/dmax of the
    centreline-distance regressor, instance-separation score): raw + blurs at 2/4/8 px, Hessian eigenvalues of the
    separation map at 2/4 px (16 features)."""
    out = []
    for k in ("tube", "reg", "sep"):
        m = maps[k].astype(np.float32)
        out += [m] + [_blur(m, s) for s in (2.0, 4.0, 8.0)]
    for s in (2.0, 4.0):
        g = _blur(maps["sep"].astype(np.float32), s)
        hxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3) / 4
        hyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3) / 4
        hxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3) / 4
        tr = hxx + hyy
        dsc = np.sqrt((hxx - hyy) ** 2 + 4 * hxy * hxy)
        out += [(tr + dsc) / 2 * s * s, (tr - dsc) / 2 * s * s]
    return np.stack(out, -1).astype(np.float32)


def polar_context(m, p_disc, n_ang=720, max_r=512):
    """Round 5 (stage 4): polar-frame context of the stage-3 arm-centre map around the decoder's disc centre.
    Arms run roughly radially, so in the (angle x radius) frame the map is smoothed along the radius only
    (sigma 6 / 12 px) and differentiated across the angle (2nd derivative at 1.5 / 4 deg: positive on an arm's
    axis, negative in the gap between two touching arms), plus the angular non-maximum ratio (map / max over
    +-5 deg) and the running minimum outward along the ray from the disc boundary. Warped back to the image (6 feats)."""
    from track import _disc
    H, W = m.shape
    pdb = cv2.GaussianBlur(p_disc.astype(np.float32), (0, 0), 1.0)
    disc, c, rd = _disc(pdb, 0.5)
    ctr = (float(c[0]), float(c[1]))
    P = cv2.warpPolar(np.ascontiguousarray(m.astype(np.float32)), (max_r, n_ang), ctr, max_r,
                      cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR)  # rows = angle, cols = radius
    feats = []
    pad = 64
    for sr in (6.0, 12.0):
        Pr = cv2.GaussianBlur(P, (0, 0), sigmaX=sr, sigmaY=1e-3)
        feats.append(Pr)
    Pr = feats[0]
    Pw = np.concatenate([Pr[-pad:], Pr, Pr[:pad]], 0)  # wrap around the angle
    for sa in (3.0, 8.0):  # bins of 0.5 deg
        g = cv2.GaussianBlur(Pw, (0, 0), sigmaX=1e-3, sigmaY=sa)
        d2 = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3) / 4
        feats.append((-d2 * sa * sa)[pad:-pad])
    mx = ndi_max(Pw, 21)[pad:-pad]
    feats.append(Pr / (mx + 1e-3))
    r0 = int(min(max(rd, 3.0), max_r - 1))
    cm = Pr.copy()
    cm[:, r0:] = np.minimum.accumulate(Pr[:, r0:], axis=1)
    cm[:, :r0] = 1.0
    feats.append(cm)
    out = []
    for f in feats:
        b = cv2.warpPolar(np.ascontiguousarray(f.astype(np.float32)), (W, H), ctr, max_r,
                          cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
        out.append(b)
    return np.stack(out, -1).astype(np.float32)


def ndi_max(a, size):
    from scipy.ndimage import maximum_filter1d
    return maximum_filter1d(a, size, axis=0)
