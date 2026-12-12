"""Cache val probability maps (float16) so post-processing can be tuned quickly.
python cache_probs.py --model runs/X/model.pkl --out runs/X/val_probs.npz [--split val]"""
import argparse, json, time
from pathlib import Path
import numpy as np, cv2
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
from predictor import Predictor
DATA = Path("$CAMPAIGN/data")
ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--out"); ap.add_argument("--split", default="val")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--procs", type=int, default=16)
ap.add_argument("--subset-rest", type=int, default=0, help="train only: crops NOT in the seed-0 subset of this size")
ap.add_argument("--subset-first", type=int, default=0, help="train only: use the crops of the seed-0 subset of this size (stage-1 crops)")
a = ap.parse_args()
rows = [json.loads(l) for l in open(DATA / f"{a.split}.jsonl")]
if a.subset_rest:
    ex = set(np.random.default_rng(0).choice(len(rows), a.subset_rest, replace=False).tolist())
    rows = [r for i, r in enumerate(rows) if i not in ex]
    rows = [rows[i] for i in np.random.default_rng(2).permutation(len(rows))]
elif a.subset_first:
    rows = [rows[i] for i in np.random.default_rng(0).choice(len(rows), a.subset_first, replace=False)]
if a.limit: rows = rows[:a.limit]
P = None
def init(model):
    global P
    import os; os.environ["OMP_NUM_THREADS"] = "1"
    P = Predictor("cpu", model=model, threads=1)
def work(r):
    img = cv2.cvtColor(cv2.imread(str(DATA / r["image"])), cv2.COLOR_BGR2RGB)
    pt, pd = P.prob_maps(img)
    return pt.astype(np.float16), pd.astype(np.float16)
from multiprocessing import Pool
t = time.time()
with Pool(a.procs, initializer=init, initargs=(a.model,)) as pool:
    res = pool.map(work, rows, chunksize=2)
tube = [x[0] for x in res]; disc = [x[1] for x in res]
print(f"{len(rows)} crops {time.time()-t:.1f}s ({len(rows)/(time.time()-t):.2f} crops/s)")
np.savez(a.out, uids=np.array([r["uid"] for r in rows]), tube=np.stack(tube), disc=np.stack(disc))
