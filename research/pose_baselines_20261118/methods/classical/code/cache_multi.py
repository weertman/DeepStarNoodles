"""Round 4: cache the c28 maps in one pass of the stack (px15 classes + px24 distance + px28 separation):
primary g3 map + disc -> OUT_g3.npz, secondary gmean map + disc -> OUT_gmean.npz (float16, same layout as cache_probs).
python cache_multi.py --split train --subset-rest 2031 --limit 700 --out runs/px28/setB"""
import argparse, json, time, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
from predictor import Predictor
DATA = Path("$CAMPAIGN/data")
M = Path("$CAMPAIGN/methods/classical/runs")
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--split", default="val")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--offset", type=int, default=0); ap.add_argument("--procs", type=int, default=16)
ap.add_argument("--subset-rest", type=int, default=0); ap.add_argument("--subset-first", type=int, default=0)
ap.add_argument("--cls", default=str(M / "px15/model.pkl")); ap.add_argument("--dist", default=str(M / "px24/model.pkl"))
ap.add_argument("--sep", default=str(M / "px28/model.pkl"))
ap.add_argument("--flip", default="", help="round 6: cache the maps of the flipped crop (flipped back): h, v or hv")
a = ap.parse_args()
rows = [json.loads(l) for l in open(DATA / f"{a.split}.jsonl")]
if a.subset_rest:
    ex = set(np.random.default_rng(0).choice(len(rows), a.subset_rest, replace=False).tolist())
    rows = [r for i, r in enumerate(rows) if i not in ex]
    rows = [rows[i] for i in np.random.default_rng(2).permutation(len(rows))]
elif a.subset_first:
    rows = [rows[i] for i in np.random.default_rng(0).choice(len(rows), a.subset_first, replace=False)]
rows = rows[a.offset:]
if a.limit: rows = rows[:a.limit]
P = None
def init():
    global P
    import os; os.environ["OMP_NUM_THREADS"] = "1"
    P = Predictor("cpu", model=a.cls, dist_model=a.dist, sep_model=a.sep,
                  dmax=12.0, comb="g3", secondary=["gmean"], threads=1, flip=a.flip)
def work(r):
    img = cv2.cvtColor(cv2.imread(str(DATA / r["image"])), cv2.COLOR_BGR2RGB)
    pt, pd = P.prob_maps(img)
    return pt.astype(np.float16), pd.astype(np.float16), P._sec[0].astype(np.float16)
from multiprocessing import Pool
t = time.time()
with Pool(a.procs, initializer=init) as pool:
    res = pool.map(work, rows, chunksize=2)
print(f"{len(rows)} crops {time.time()-t:.1f}s", flush=True)
u = np.array([r["uid"] for r in rows]); disc = np.stack([x[1] for x in res])
np.savez(a.out + "_g3.npz", uids=u, tube=np.stack([x[0] for x in res]), disc=disc)
np.savez(a.out + "_gmean.npz", uids=u, tube=np.stack([x[2] for x in res]), disc=disc)
