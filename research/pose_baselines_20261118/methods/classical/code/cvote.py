"""Round 4: disc-centre localisation from a per-pixel regression of the distance to the disc centre (px27).
Every confident star pixel p with predicted distance d_p votes for the centre (Hough transform with a learned radius):
  circle: on the full circle of radius d_p around p
  ray:    at p +- d_p * u_p, u_p = local ridge direction of the arm-centre map (arms are radial)
  arc:    on the circle, weighted by the alignment of (c - p) with the ridge axis (soft ray)
plus a direct term exp(-d_p / tau) (pixels that believe they are the centre).
"""
import numpy as np
import cv2


def ridge_dir(p_tube, sigma=3.0):
    R = cv2.GaussianBlur(p_tube.astype(np.float32), (0, 0), sigma)
    hxx = cv2.Sobel(R, cv2.CV_32F, 2, 0, ksize=3); hyy = cv2.Sobel(R, cv2.CV_32F, 0, 2, ksize=3)
    hxy = cv2.Sobel(R, cv2.CV_32F, 1, 1, ksize=3)
    th = 0.5 * np.arctan2(2 * hxy, hxx - hyy)  # direction of max curvature (across the ridge)
    return th + np.pi / 2  # along the ridge


def vote_centre(p_tube, p_disc, dmap, mode="arc", t=0.4, step=2, blur=6.0, w_direct=0.0, tau=10.0, kappa=4.0,
                n_ang=48, w_disc=0.0, min_d=6.0):
    H, W = p_tube.shape
    acc = np.zeros((H, W), np.float32)
    star = np.maximum(p_tube, p_disc)
    m = np.zeros((H, W), bool); m[::step, ::step] = True
    m &= star > t
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return np.array([W / 2, H / 2]), 0.0, acc
    w = star[ys, xs].astype(np.float32)
    d = np.maximum(dmap[ys, xs].astype(np.float32), 0)
    far = d >= min_d
    if mode in ("arc", "circle"):
        ang = np.linspace(0, 2 * np.pi, n_ang, endpoint=False).astype(np.float32)
        px = xs[far, None] + d[far, None] * np.cos(ang)[None]
        py = ys[far, None] + d[far, None] * np.sin(ang)[None]
        ww = np.repeat(w[far, None] / n_ang * (2 * np.pi), n_ang, 1)  # per-pixel total mass ~ w
        if mode == "arc":
            th = ridge_dir(p_tube)[ys[far], xs[far]]
            al = np.abs(np.cos(ang[None] - th[:, None]))  # alignment of the vote direction with the ridge axis
            k = np.exp(kappa * (al - 1))
            ww = w[far, None] * k / np.maximum(k.sum(1, keepdims=True), 1e-6)
        ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        np.add.at(acc, (py[ok].astype(int), px[ok].astype(int)), ww[ok])
    elif mode == "ray":
        th = ridge_dir(p_tube)[ys[far], xs[far]]
        for sgn in (-1, 1):
            px = xs[far] + sgn * d[far] * np.cos(th); py = ys[far] + sgn * d[far] * np.sin(th)
            ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
            np.add.at(acc, (py[ok].astype(int), px[ok].astype(int)), 0.5 * w[far][ok])
    if w_direct > 0:
        np.add.at(acc, (ys, xs), w_direct * w * np.exp(-d / tau))
    if w_disc > 0:
        acc[::step, ::step] += w_disc * p_disc[::step, ::step]
    if blur:
        acc = cv2.GaussianBlur(acc, (0, 0), blur)
    k = int(np.argmax(acc))
    cy, cx = divmod(k, W)
    return np.array([cx, cy], np.float64), float(acc.max()), acc
