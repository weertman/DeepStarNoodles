"""Extra seeds: endpoints of the support skeleton that are not near a tip peak (>=0.05) -> traced (src=1)."""
import sys, pickle, time; sys.path.insert(0, '.')
from sup import *
from skimage.morphology import skeletonize
from scipy.ndimage import convolve
split, tag = sys.argv[1], sys.argv[2]
torch.set_num_threads(8)
def endpoints(hf):
    sk = skeletonize(hf[1] > 0.5)
    nb = convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant")
    ys, xs = np.nonzero(sk & (nb == 2))
    return np.stack([xs, ys], 1).astype(np.float32)
def seed_fn(u, hf):
    e = endpoints(hf)
    if not len(e): return np.zeros((0, 4), np.float32)
    tips = find_peaks(hf[3], 0.05, 4)
    if len(tips):
        dd = np.sqrt(((e[:, None] - tips[None, :, :2]) ** 2).sum(-1)).min(1); e = e[dd > 8]
    sc = hf[3][e[:, 1].astype(int), e[:, 0].astype(int)] if len(e) else np.zeros(0)
    return np.concatenate([e, sc[:, None], np.ones((len(e), 1))], 1).astype(np.float32)
cache = hc.load_cache(split)
tracer, params = hc.load_tracer("cuda")
t = time.time(); W = trace_superset(cache, tracer, params, seed_fn)
print("traced", sum(len(v) for v in W.values()), "extra walkers in", time.time() - t, flush=True)
pickle.dump(W, open(f"$SCRATCH/extra_{tag}.pkl", "wb"))
