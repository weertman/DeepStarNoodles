"""Round 4: post-processing of selected arms on candidate dumps (smoothing, base extension, tip trim).
python postproc.py VAL_DUMP CLF THR"""
import pickle, sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, '.')
from scoring import resample, chamfer, match_arms
from trace_ctx import select
from scipy.ndimage import gaussian_filter1d

def smooth(q, s):
    if s <= 0 or len(q) < 4:
        return q
    r = resample(q, 1.0)
    return np.stack([gaussian_filter1d(r[:, 0], s, mode="nearest"), gaussian_filter1d(r[:, 1], s, mode="nearest")], 1)

def ext_base(q, c, e):
    """prepend e px along the direction from the base towards the disc centre"""
    if e <= 0:
        return q
    u = c - q[0]; n = np.linalg.norm(u)
    if n < 1e-3:
        return q
    return np.concatenate([[q[0] + u / n * min(e, n)], q])

def trim_tip(q, f):
    if f >= 1:
        return q
    r = resample(q, 1.0); return r[:max(4, int(round(len(r) * f)))]

V = None; S = None
def init(vp, sc):
    global V, S
    V = vp; S = sc
def run(args):
    i, (thr, s, e, f) = args
    d = V[i]
    sel = select(d, S[i], thr)
    out = [trim_tip(smooth(ext_base(np.asarray(q, np.float32), d["c"], e), s), f) for q in sel]
    m = match_arms([q for q in out if len(q) >= 2], d["gt"], 8.0)
    return m["tp"], m["fp"], m["fn"]
if __name__ == "__main__":
    V0 = pickle.load(open(sys.argv[1], "rb")); clf = pickle.load(open(sys.argv[2], "rb"))["clf"]
    thr = float(sys.argv[3])
    S0 = [clf.predict_proba(d["F"])[:, 1] if len(d["F"]) else np.zeros(0) for d in V0]
    grid = json.loads(sys.argv[4]) if len(sys.argv) > 4 else [[0, 0, 1], [1, 0, 1], [2, 0, 1], [4, 0, 1], [0, 5, 1], [0, 10, 1], [0, 0, 0.95], [2, 5, 1]]
    with Pool(16, initializer=init, initargs=(V0, S0)) as p:
        for s, e, f in grid:
            tp, fp, fn = np.array(p.map(run, [(i, (thr, s, e, f)) for i in range(len(V0))], chunksize=4)).sum(0)
            print(f"smooth {s} ext {e} trim {f}: P {tp/(tp+fp):.4f} R {tp/(tp+fn):.4f} F1 {2*tp/(2*tp+fp+fn):.4f}", flush=True)
