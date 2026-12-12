"""Check the deployable chain (s1dec, batched GPU gathers) against the lens reference code (per crop, CPU numpy);
time both on val. usage: check_gather.py [n_crops]"""
import sys, time, numpy as np, torch, json
import lib
import rescore as lens_rescore, endfix as lens_endfix
from s1dec.decode import Stage1Decoder
from threadpoolctl import threadpool_limits
torch.set_num_threads(1)
arms = lib.load_dump("val", "wide"); uids = list(arms)[:int(sys.argv[1]) if len(sys.argv) > 1 else None]
dec = Stage1Decoder(); R0 = lens_rescore.Rescorer(); F0 = lens_endfix.EndFix.load()
raws = dict(lib.iter_raw("val", uids))
same = tot = 0; T = dict(ref_cpu=0., s1_cpu=0., s1_gpu=0.); n = 0
with threadpool_limits(1):
  for rep in range(2):
    for i in range(0, len(uids), 16):
        b = uids[i:i + 16]; rc = torch.stack([raws[u] for u in b]); rg = rc.cuda(); torch.cuda.synchronize()
        t0 = time.perf_counter()
        ref = [F0(raws[u][:10], k) if k else k for u, k in zip(b, R0([[dict(a) for a in arms[u]] for u in b], [raws[u].numpy() for u in b]))]
        t1 = time.perf_counter(); C = dec.post([[dict(a) for a in arms[u]] for u in b], rc)
        t2 = time.perf_counter(); G = dec.post([[dict(a) for a in arms[u]] for u in b], rg); torch.cuda.synchronize(); t3 = time.perf_counter()
        if rep:
            T["ref_cpu"] += t1 - t0; T["s1_cpu"] += t2 - t1; T["s1_gpu"] += t3 - t2; n += len(b)
            for x, y, z in zip(ref, C, G):
                tot += 1
                same += len(x) == len(y) == len(z) and all(np.abs(np.asarray(p["polyline"]) - np.asarray(q["polyline"])).max() < 1e-3
                                                          and np.abs(np.asarray(p["polyline"]) - np.asarray(r["polyline"])).max() < 1e-3 for p, q, r in zip(x, y, z))
print(json.dumps(dict(crops_identical=f"{same}/{tot}", **{k + "_ms": round(1000 * v / n, 2) for k, v in T.items()})))
