#!/usr/bin/env python3
"""Run any method's predictor on exported crops: predictions for scoring, or a timing benchmark.

A method provides a file predictor.py with

    class Predictor:
        def __init__(self, device: str, **config): ...           # loads weights; may compile/warm up
        def predict(self, images: list[np.ndarray]) -> list[list[np.ndarray]]:
            # images: HxWx3 uint8 RGB, 512x512. Returns, per image, arm polylines (N_i x 2 float,
            # 512-px crop coordinates, base->tip or tip->base). Everything the method needs after the
            # image is decoded happens inside predict(): preprocessing, network, post-processing.

    python run_predictor.py --predictor M/final/predictor.py --labels data/val.jsonl --out preds.json [--config cfg.json]
    python run_predictor.py ... --bench --batch-sizes 1,4,8,16,32 --bench-out timing.json

Timing: images decoded into RAM first; per batch the clock runs from the list of uint8 arrays to the
returned polylines, with torch.cuda.synchronize() before stopping. 20 warm-up crops are discarded.
Reports crops/s per batch size and per-crop latency (p50, p90) at batch 1.
"""
import argparse, importlib.util, json, time
from pathlib import Path
import numpy as np
from PIL import Image

def sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass

ap = argparse.ArgumentParser()
ap.add_argument("--predictor", required=True); ap.add_argument("--labels", required=True)
ap.add_argument("--out"); ap.add_argument("--config"); ap.add_argument("--device", default="cuda")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--bench", action="store_true"); ap.add_argument("--batch-sizes", default="1,4,8,16,32")
ap.add_argument("--bench-out"); ap.add_argument("--bench-crops", type=int, default=0, help="0 = all")
a = ap.parse_args()
spec = importlib.util.spec_from_file_location("method_predictor", a.predictor)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
cfg = json.loads(Path(a.config).read_text()) if a.config else {}
root = Path(a.labels).parent
rows = [json.loads(l) for l in open(a.labels)]
images = [np.asarray(Image.open(root / r["image"]).convert("RGB")) for r in rows]
t_load = time.time(); pred = mod.Predictor(a.device, **cfg); t_load = time.time() - t_load

def run(bs, imgs):
    out, times = [], []
    for i in range(0, len(imgs), bs):
        b = imgs[i:i + bs]; sync(); t = time.perf_counter()
        res = pred.predict(b); sync(); times.append((time.perf_counter() - t, len(b)))
        out += res
    return out, times

if not a.bench:
    polys, times = run(a.batch, images)
    preds = {r["uid"]: [np.asarray(p, float).reshape(-1, 2).round(3).tolist() for p in ps] for r, ps in zip(rows, polys)}
    Path(a.out).write_text(json.dumps(preds))
    print(json.dumps({"crops": len(preds), "load_s": round(t_load, 2), "predict_s": round(sum(t for t, _ in times), 2)}))
else:
    n = a.bench_crops or len(images); imgs = images[:n]
    run(1, images[:20])                                    # warm-up
    report = {"crops": n, "load_s": round(t_load, 2), "by_batch": {}}
    for bs in [int(x) for x in a.batch_sizes.split(",")]:
        try:
            _, times = run(bs, imgs)
        except Exception as e:                             # e.g. out of memory
            report["by_batch"][bs] = {"error": str(e)[:200]}; continue
        total = sum(t for t, _ in times)
        entry = {"crops_per_s": round(n / total, 2)}
        if bs == 1:
            per = np.array([t for t, _ in times]) * 1000
            entry.update(latency_ms_p50=round(float(np.median(per)), 2), latency_ms_p90=round(float(np.percentile(per, 90)), 2))
        report["by_batch"][bs] = entry
    try:
        import torch
        report["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except ImportError:
        report["gpu"] = "cpu"
    print(json.dumps(report, indent=1))
    if a.bench_out:
        Path(a.bench_out).write_text(json.dumps(report, indent=1))
