#!/usr/bin/env python3
"""Multi-process throughput of ours_fast_predictor (the package's normal deployment: several resident processes
on one GPU, under CUDA MPS). Note only; the common benchmark is single-process (run_predictor.py --bench).

    mp_bench.py --predictor P --config C --labels data/val.jsonl --procs 4 --passes 3 --out mp.json

Each worker loads its own Predictor (compile + capture in __init__, untimed), decodes its round-robin shard of the
crops into RAM, waits at a barrier, then runs predict([crop]) (batch 1) over its shard `passes` times. Throughput =
all crops processed / (last worker end - common start). Per-worker torch.cuda.max_memory_allocated (whole process) is recorded.
"""
import argparse, importlib.util, json, multiprocessing as mp, time
from pathlib import Path


def worker(rank, a, barrier, q):
    import numpy as np, torch
    from PIL import Image
    spec = importlib.util.spec_from_file_location("method_predictor", a.predictor)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    cfg = json.loads(Path(a.config).read_text()) if a.config else {}
    root = Path(a.labels).parent
    rows = [json.loads(l) for l in open(a.labels)][rank::a.procs]
    imgs = [np.asarray(Image.open(root / r["image"]).convert("RGB")) for r in rows]
    pred = mod.Predictor("cuda", **cfg)
    for im in imgs[:5]:
        pred.predict([im])
    torch.cuda.synchronize()
    barrier.wait()
    t0 = time.perf_counter()
    n = 0
    for _ in range(a.passes):
        for im in imgs:
            pred.predict([im]); n += 1
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    q.put({"rank": rank, "crops": n, "start": t0, "end": t1,
           "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictor", required=True); ap.add_argument("--config"); ap.add_argument("--labels", required=True)
    ap.add_argument("--procs", type=int, default=4); ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--out")
    a = ap.parse_args()
    ctx = mp.get_context("spawn")
    barrier, q = ctx.Barrier(a.procs), ctx.Queue()
    ps = [ctx.Process(target=worker, args=(r, a, barrier, q)) for r in range(a.procs)]
    for p in ps: p.start()
    res = [q.get() for _ in ps]
    for p in ps: p.join()
    start, end = min(r["start"] for r in res), max(r["end"] for r in res)
    crops = sum(r["crops"] for r in res)
    out = {"procs": a.procs, "passes": a.passes, "crops": crops, "seconds": round(end - start, 3),
           "crops_per_s": round(crops / (end - start), 2),
           "start_skew_ms": round((max(r["start"] for r in res) - start) * 1000, 1),
           "peak_alloc_mb_per_proc": [r["peak_alloc_mb"] for r in sorted(res, key=lambda r: r["rank"])]}
    print(json.dumps(out))
    if a.out: Path(a.out).write_text(json.dumps(out, indent=1))
