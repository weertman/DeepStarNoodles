"""Check fast_gensample against DLC's original GenerativeSampler on real train arms (distributions, speed).

    python test_fast_gensample.py [n_draws]
Compares, per keypoint, the distribution of the distance between the synthesized condition and (a) its own GT
keypoint, (b) the nearest other-arm keypoint, plus the fraction of keypoints kept, for the original and fast
implementations on the same inputs.
"""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deeplabcut.pose_estimation_pytorch.data.generative_sampling import GenerativeSampler
import fast_gensample  # noqa: E402  (patches __call__)
from make_project import resample  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 150
rows = [json.loads(l) for l in open("/workspace/pb/data/train.jsonl")]
rng = np.random.default_rng(0)
s = GenerativeSampler(8, keypoint_sigmas=0.1, jitter_prob=0.16, swap_prob=0.08, inv_prob=0.03, miss_prob=0.1)
res = {"orig": [], "fast": []}
tim = {"orig": 0.0, "fast": 0.0}
for r in [rows[i] for i in rng.choice(len(rows), 6, replace=False)]:
    arms = np.stack([resample(np.asarray(a, float), 8) for a in r["arms_raw"]])
    kp = np.concatenate([arms, np.ones((len(arms), 8, 1))], -1)
    for a in range(min(3, len(kp))):
        me, near = kp[a], np.delete(kp, a, 0)
        x0, y0 = me[:, :2].min(0) - 20; x1, y1 = me[:, :2].max(0) + 20
        area = float((x1 - x0) * (y1 - y0))
        for name, fn in (("orig", fast_gensample._orig_call), ("fast", fast_gensample.fast_call)):
            t = time.time()
            for _ in range(n):
                out = fn(s, me.copy(), near.copy(), area, (512, 512))
                d_own = np.linalg.norm(out[:, :2] - me[:, :2], axis=1)
                d_oth = np.min(np.linalg.norm(near[:, :, None, :2] - out[None, None, :, :2], axis=-1), axis=(0, 1)) if len(near) else np.full(8, np.nan)
                res[name].append(np.stack([d_own, d_oth, out[:, 2] > 0], 1))
            tim[name] += time.time() - t
for name in res:
    a = np.stack(res[name])  # (draws, 8, 3)
    own = a[..., 0].ravel(); oth = a[..., 1].ravel()
    print(name, "s/call %.4f" % (tim[name] / len(a)), "kept %.3f" % a[..., 2].mean(),
          "own-dist q10/50/90/99 %s" % np.round(np.percentile(own, [10, 50, 90, 99]), 2),
          "frac own>ks50-ish(>15px) %.3f" % (own > 15).mean(),
          "frac nearer other arm %.3f" % (oth < own).mean())
