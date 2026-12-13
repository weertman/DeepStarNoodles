import time, torch, numpy as np, lib, hc, endfix, sys, json
torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
A = lib.load_trace('val', 'base'); cache = hc.load_cache('val'); fix = endfix.EndFix.load(); us = list(A)
raws = {u: cache[u]['raw'][:10] for u in us}
fix.batch([raws[u] for u in us[:16]], [A[u] for u in us[:16]])
res = {}
for rep in range(3):
    t0 = time.perf_counter(); out = {}
    for i in range(0, len(us), 16):
        b = us[i:i + 16]
        for u, a in zip(b, fix.batch([raws[u] for u in b], [A[u] for u in b])): out[u] = a
    res.setdefault('ms', []).append((time.perf_counter() - t0) / len(us) * 1000)
P = {u: [a['polyline'] for a in v] for u, v in out.items()}
print(json.dumps({'threads': torch.get_num_threads(), 'ms_per_crop_batch16': [round(x, 2) for x in res['ms']], **hc.score(P)}))
