"""Hough-style disc-centre voting: every arm-ridge pixel votes along its ridge direction (both ways).
Arms are radial near the disc, so the votes pile up where the arms converge."""
import numpy as np
import cv2


def ridge_vote(p_tube, t=0.5, sigma=3.0, length=120, step=2, blur=6.0):
    R = cv2.GaussianBlur(p_tube.astype(np.float32), (0, 0), sigma)
    hxx = cv2.Sobel(R, cv2.CV_32F, 2, 0, ksize=3); hyy = cv2.Sobel(R, cv2.CV_32F, 0, 2, ksize=3)
    hxy = cv2.Sobel(R, cv2.CV_32F, 1, 1, ksize=3)
    # ridge direction = eigenvector of the larger (less negative) eigenvalue; normal = most negative curvature
    th = 0.5 * np.arctan2(2 * hxy, hxx - hyy)  # direction of max curvature
    lam_n = 0.5 * (hxx + hyy) - 0.5 * np.sqrt((hxx - hyy) ** 2 + 4 * hxy ** 2)
    m = (p_tube > t) & (lam_n < 0)
    m[::step] &= True
    ys, xs = np.nonzero(m)
    sel = ((ys % step) == 0) & ((xs % step) == 0)
    ys, xs = ys[sel], xs[sel]
    H, W = R.shape
    acc = np.zeros((H, W), np.float32)
    # ridge direction: perpendicular to the max-curvature direction
    a = th[ys, xs]
    dx, dy = np.cos(a), np.sin(a)
    tmp = np.zeros((H, W), np.uint8)
    ts = np.arange(4, length, 2.0)
    for sgn in (-1, 1):
        px = xs[:, None] + sgn * dx[:, None] * ts[None]
        py = ys[:, None] + sgn * dy[:, None] * ts[None]
        ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        np.add.at(acc, (py[ok].astype(int), px[ok].astype(int)), 1.0)
    if blur:
        acc = cv2.GaussianBlur(acc, (0, 0), blur)
    return acc / max(acc.max(), 1e-6)
