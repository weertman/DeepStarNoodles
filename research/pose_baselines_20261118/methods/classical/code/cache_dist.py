"""Round 3: cache the distance-regression map (float16) for the crops of an existing prob cache (same order)."""
import argparse, json, time, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
from predictor import Predictor
DATA = Path("$CAMPAIGN/data")
ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--like"); ap.add_argument("--split", default="val")
ap.add_argument("--out"); ap.add_argument("--procs", type=int, default=12)
a = ap.parse_args()
uids = np.load(a.like)["uids"]
rows = {json.loads(l)["uid"]: json.loads(l) for l in open(DATA / f"{a.split}.jsonl")}
P = None
def init(model):
    global P
    import os; os.environ["OMP_NUM_THREADS"] = "1"
    P = Predictor("cpu", model=model, threads=1)
def work(u):
    img = cv2.cvtColor(cv2.imread(str(DATA / rows[u]["image"])), cv2.COLOR_BGR2RGB)
    return P.prob_maps(img)[0].astype(np.float16)
from multiprocessing import Pool
t = time.time()
with Pool(a.procs, initializer=init, initargs=(a.model,)) as pool:
    res = pool.map(work, list(uids), chunksize=2)
print(f"{len(uids)} crops {time.time()-t:.1f}s")
np.savez(a.out, uids=uids, dist=np.stack(res))
