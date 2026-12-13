"""Overhead of the stage-1 decoding chain on val (478 crops, batches of 16).
(a) GPU tracer: published params vs WIDE params, interleaved reps (stock tracer code; includes its host post).
(b) post chain alone (rescore + EndFix), raw already on CPU, single thread; and from GPU raw incl. the D2H copy.
(c) the published built-in dedup it replaces is inside (a)."""
import time, json, sys, numpy as np, torch
import lib, hc
from s1dec.decode import Stage1Decoder
torch.set_num_threads(8)
cache = hc.load_cache("val"); uids = list(cache); B = 16
tr, p_pub = hc.load_tracer("cuda"); dec = Stage1Decoder(); p_wide = dec.tracer_params(p_pub)
def trace_t(params):
    torch.cuda.synchronize(); t = time.perf_counter(); out = hc.trace(cache, tr, params); torch.cuda.synchronize()
    return out, 1000 * (time.perf_counter() - t) / len(uids)
res = {"trace_pub_ms": [], "trace_wide_ms": []}
for rep in range(3):
    _, t1 = trace_t(p_pub); arms, t2 = trace_t(p_wide)
    res["trace_pub_ms"].append(round(t1, 2)); res["trace_wide_ms"].append(round(t2, 2)); print(rep, t1, t2, flush=True)
torch.set_num_threads(1)
def post_cpu():
    t = time.perf_counter(); tR = tF = 0.0
    for i in range(0, len(uids), B):
        b = uids[i:i + B]; raw = torch.stack([cache[u]["raw"] for u in b])
        A = [[dict(a) for a in arms[u]] for u in b]
        t0 = time.perf_counter(); A = dec.R(A, list(raw.numpy())); t1 = time.perf_counter()
        A = dec.F.batch([raw[k, :10] for k in range(len(b))], A); t2 = time.perf_counter()
        tR += t1 - t0; tF += t2 - t1
    return 1000 * tR / len(uids), 1000 * tF / len(uids)
from threadpoolctl import threadpool_limits
with threadpool_limits(1):
    post_cpu()
    reps = [post_cpu() for _ in range(3)]
res["post_cpu_rescore_ms"] = [round(r[0], 2) for r in reps]; res["post_cpu_endfix_ms"] = [round(r[1], 2) for r in reps]
# from GPU raw including the device->host copy of the 18 maps
tt = []
for _ in range(2):
    tot = 0.0
    for i in range(0, len(uids), B):
        b = uids[i:i + B]; raw = torch.stack([cache[u]["raw"] for u in b]).cuda(); torch.cuda.synchronize()
        A = [[dict(a) for a in arms[u]] for u in b]
        t0 = time.perf_counter(); dec.post(A, raw); torch.cuda.synchronize(); tot += time.perf_counter() - t0
    tt.append(round(1000 * tot / len(uids), 2))
res["post_from_gpu_raw_ms"] = tt
print(json.dumps(res)); json.dump(res, open(lib.ST / "timing_val.json", "w"), indent=1)
