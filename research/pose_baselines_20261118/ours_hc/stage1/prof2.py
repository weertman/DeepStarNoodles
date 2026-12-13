import cProfile, pstats, torch, numpy as np
import lib
from s1dec.decode import Stage1Decoder
torch.set_num_threads(1)
arms = lib.load_dump("val", "wide"); uids = list(arms)[:160]
dec = Stage1Decoder(); raws = dict(lib.iter_raw("val", uids))
batches = [(b, torch.stack([raws[u] for u in b]).cuda()) for b in [uids[i:i + 16] for i in range(0, len(uids), 16)]]
def run():
    for b, rg in batches: dec.post([[dict(a) for a in arms[u]] for u in b], rg)
    torch.cuda.synchronize()
run()
cProfile.run("run()", "$SCRATCH/p.prof")
pstats.Stats("$SCRATCH/p.prof").sort_stats("cumulative").print_stats(25)
