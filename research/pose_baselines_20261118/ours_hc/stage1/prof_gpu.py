import time, numpy as np, torch, json
import lib
from s1dec.decode import Stage1Decoder
from threadpoolctl import threadpool_limits
torch.set_num_threads(1)
arms = lib.load_dump("val", "wide"); uids = list(arms)[:320]
dec = Stage1Decoder(); raws = dict(lib.iter_raw("val", uids))
T = dict(res_cpu=0., fix_cpu=0., res_gpu=0., fix_gpu=0.); n = 0
with threadpool_limits(1):
  for rep in range(2):
    for i in range(0, len(uids), 16):
        b = uids[i:i + 16]; rc = torch.stack([raws[u] for u in b]); rg = rc.cuda(); torch.cuda.synchronize()
        for nm, r in (("cpu", rc), ("gpu", rg)):
            A = [[dict(a) for a in arms[u]] for u in b]
            t0 = time.perf_counter(); maps = [r[k].float() for k in range(len(b))]; K = dec.R(A, maps); t1 = time.perf_counter()
            dec.F.batch([r[k, :10] for k in range(len(b))], K); torch.cuda.synchronize(); t2 = time.perf_counter()
            if rep: T["res_" + nm] += t1 - t0; T["fix_" + nm] += t2 - t1
        if rep: n += len(b)
print(json.dumps({k: round(1000 * v / n, 2) for k, v in T.items()}))
