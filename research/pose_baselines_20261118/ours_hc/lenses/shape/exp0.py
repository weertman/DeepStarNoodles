from run import *
from common import _smooth_resample
from scipy.signal import savgol_filter
arms = load_arms()
for w, s in [(3, 4), (1, 4), (5, 2), (1, 2), (7, 4)]:
    run(f"E04 tracer smooth_window={w} resample_spacing={s} (from raw walker path)", lambda a, m, w=w, s=s: _smooth_resample(a["raw"], w, s), arms)
def sg(a, m, win=5, order=2):
    p = np.asarray(a["raw"], np.float64)
    if len(p) > win:
        q = savgol_filter(p, win, order, axis=0, mode="interp"); q[0], q[-1] = p[0], p[-1]
    else:
        q = p
    return _smooth_resample(q.astype(np.float32), 1, 4.0)
for win, order in [(5, 2), (7, 3), (9, 3)]:
    run(f"E05 savgol win={win} order={order} on raw walker path", lambda a, m, win=win, order=order: sg(a, m, win, order), arms)
