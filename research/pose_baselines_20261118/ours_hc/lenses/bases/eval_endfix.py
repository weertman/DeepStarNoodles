"""Apply EndFix to the official val trace (traces/val_base.pkl from hc.trace), score with hc.score, time it."""
import sys, time, json, numpy as np, torch, lib, hc, endfix
blend = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
dev = sys.argv[2] if len(sys.argv) > 2 else 'cpu'
torch.set_num_threads(8)
A = lib.load_trace('val', 'base'); cache = hc.load_cache('val'); fix = endfix.EndFix.load(blend=blend)
raws = {u: cache[u]['raw'][:10].to(dev) for u in A}
fix(raws[next(iter(A))], A[next(iter(A))])  # warm-up
if dev == 'cuda': torch.cuda.synchronize()
t0 = time.perf_counter(); out = {u: fix(raws[u], A[u]) for u in A}
if dev == 'cuda': torch.cuda.synchronize()
ms = (time.perf_counter() - t0) / len(A) * 1000
P = {u: [a['polyline'] for a in v] for u, v in out.items()}
r = lib.summarize(P); r.update(exp=f'endfix_final_b{blend}_{dev}', ms_per_crop=round(ms, 2)); lib.log_result(r)
print(json.dumps({k: r[k] for k in ['exp', 'ms_per_crop', 'p_8', 'r_8', 'f1_8', 'p_4', 'r_4', 'f1_4', 'f1_2', 'base_dist', 'len_ratio']}))
