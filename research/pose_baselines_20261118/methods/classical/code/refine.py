"""Round 3: refine selected arm polylines with an open active contour (snake) on the smoothed arm-centre map."""
import numpy as np, cv2
from scoring import resample


def refine(q, R, alpha=0.01, beta=1.0, gamma=0.1, w_line=1.0, w_edge=0.0, step=4.0, iters=100, fix_base=False):
    from skimage.segmentation import active_contour
    r = resample(np.asarray(q, np.float32), step)
    if len(r) < 4:
        return q
    snake = active_contour(R, r[:, ::-1].astype(float), alpha=alpha, beta=beta, gamma=gamma, w_line=w_line,
                           w_edge=w_edge, max_num_iter=iters, boundary_condition="fixed-free" if fix_base else "free")
    return snake[:, ::-1].astype(np.float32)
