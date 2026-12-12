"""Pool recall of candidate dumps: fraction of GT arms with any candidate within 8 px Chamfer (every k-th crop)."""
import pickle, sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0, '.')
from scoring import resample, chamfer
def one(d):
    P = [resample(q) for q in d["polys"]]
    best = [min([chamfer(p, g) for p in P] + [99.0]) for g in d["gt"]]
    return np.array(best)
if __name__ == "__main__":
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    for f in sys.argv[1].split(","):
        D = pickle.load(open(f, "rb"))[::k]
        with Pool(8) as p:
            B = np.concatenate(p.map(one, D))
        print(f.split("/")[-1], "GT", len(B), "pool<=8 %.3f  <=12 %.3f" % ((B <= 8).mean(), (B <= 12).mean()), "cands/crop %.0f" % np.mean([len(d["polys"]) for d in D]))
