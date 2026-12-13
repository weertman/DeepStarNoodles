#!/usr/bin/env python3
"""Build bench/SUMMARY.md from the BASE-version timing JSONs (bench/<key>_base_rep<N>.json).

Base version = one trained model's own weights, each network run once per crop (no TTA, ensemble, soup, multi-scale).
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BS = ["1", "4", "8", "16", "32"]

# key -> (label, precision mode, F1 source)
META = {
    "ours": ("Ours (published: Hydra + GRU tracer)", "fp32 (reference code)", None),
    "yolo_pose": ("YOLO26s-pose (e012)", "fp16 (ultralytics half)", "methods/yolo_pose/final/val_metrics_base.json"),
    "keypoint_rcnn": ("Keypoint R-CNN (e15)", "fp16 autocast (AMP)", "methods/keypoint_rcnn/final/val_metrics_base.json"),
    "sleap": ("SLEAP top-down (n4 centroid + n4 CI)", "fp32", "methods/sleap/final/val_metrics_base.json"),
    "dlc": ("DeepLabCut DEKR-W32 (snapshot-040)", "fp32", "methods/dlc/final/val_metrics_base.json"),
    "armseg": ("Arm instance segmentation, YOLO26s-seg (e012)", "fp16 (ultralytics half)", "methods/armseg/final/val_metrics_base.json"),
    "classical": ("Classical pixel cascade + trace classifier (CPU)", "fp64/fp32 on CPU", "methods/classical/final/val_metrics_base.json"),
}
OURS_F1 = 0.8012


def f1(key):
    if key == "ours":
        return OURS_F1, "given (published pipeline, val)"
    src = META[key][2]
    return json.loads((ROOT / src).read_text())["f1"], src


def load():
    runs = {}
    for f in sorted(HERE.glob("*_base_rep[0-9].json")):
        key, rep = f.stem.rsplit("_base_rep", 1)
        runs.setdefault(key, {})[int(rep)] = json.loads(f.read_text())
    return runs


def cps(d, b):
    e = d.get("by_batch", {}).get(b)
    if e is None:
        return None
    return e.get("crops_per_s")


def fmt(x, nd=2):
    return "–" if x is None else f"{x:.{nd}f}"


def main():
    runs = load()
    keys = [k for k in META if k in runs]
    L = ["# Common speed benchmark, base versions: arm tracing on the 478 val crops", "",
         "Base version = one trained model's own weights, each network run once per crop (no test-time augmentation,",
         "no ensembles or weight soups, one input scale). Multi-pass variants are not reported.", "",
         "Machine: RunPod pod pose-b, one NVIDIA RTX A5000 24 GB (driver 595.112.07, CUDA 13.2 driver API); container",
         "CPU quota 7.65 CPUs (cgroup v1 cfs_quota 765000 / period 100000; 96 host CPUs visible).",
         "Protocol: `harness/run_predictor.py --bench` unchanged (images decoded into RAM first; per batch the clock runs",
         "from the list of uint8 arrays to the returned polylines, `torch.cuda.synchronize()` before stopping; 20 warm-up",
         "crops discarded), driven by `bench_wrap.py`, which only adds peak-memory bookkeeping. Before every run",
         "nvidia-smi showed no compute process and < 100 MiB used (saved in each JSON as `gpu_before`).",
         "Each configuration ran twice; run order and deviations in the notes below. Raw JSONs: `<key>_base_rep<N>.json`.", "",
         "crops/s = mean of the two repeats. Best = highest mean crops/s over batch sizes. Latency = per-crop wall",
         "time at batch 1 (mean of the repeats' p50 and p90). Peak GPU memory = `torch.cuda.max_memory_allocated`",
         "over the whole run (max of the repeats); in brackets the nvidia-smi device peak (sampled every 200 ms,",
         "includes CUDA context and allocator cache).", "",
         "| method | precision | crops timed | b1 | b4 | b8 | b16 | b32 | best crops/s (batch) | b1 latency p50 / p90 (ms) | peak GPU mem MiB [smi] | val F1 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    raw = ["", "## Per-repeat crops/s (rep1 / rep2)", "",
           "| method | b1 | b4 | b8 | b16 | b32 | load s | failed batch sizes |", "|---|---|---|---|---|---|---|---|"]
    srcs = []
    for k in keys:
        reps = [runs[k][i] for i in sorted(runs[k])]
        means = {}
        for b in BS:
            v = [cps(d, b) for d in reps]
            means[b] = sum(v) / len(v) if all(x is not None for x in v) and v else None
        ok = {b: m for b, m in means.items() if m is not None}
        bb = max(ok, key=ok.get) if ok else None
        p50 = [d["by_batch"]["1"].get("latency_ms_p50") for d in reps if "1" in d.get("by_batch", {})]
        p90 = [d["by_batch"]["1"].get("latency_ms_p90") for d in reps if "1" in d.get("by_batch", {})]
        p50 = [x for x in p50 if x is not None]; p90 = [x for x in p90 if x is not None]
        lat = f"{sum(p50)/len(p50):.1f} / {sum(p90)/len(p90):.1f}" if p50 and p90 else "–"
        cpu = all(d.get("gpu") == "cpu" for d in reps)
        tp = [d.get("torch_peak_alloc_mb") for d in reps if d.get("torch_peak_alloc_mb")]
        sp = [d.get("smi_peak_mem_used_mib") for d in reps if d.get("smi_peak_mem_used_mib")]
        mem = "none (CPU)" if cpu else (f"{max(tp):.0f}" if tp else "–") + (f" [{max(sp):.0f}]" if sp else "")
        crops = "/".join(sorted({str(d.get("crops")) for d in reps}))
        val, src = f1(k); srcs.append(f"- {META[k][0]}: {src}")
        L.append(f"| {META[k][0]} | {META[k][1]} | {crops} | " + " | ".join(fmt(means[b]) for b in BS)
                 + f" | {fmt(ok.get(bb))} ({bb}) | {lat} | {mem} | {val:.4f} |")
        fails = sorted({b + ": " + d["by_batch"][b]["error"][:80] for d in reps for b in d.get("by_batch", {})
                        if "error" in d["by_batch"][b]})
        raw.append(f"| {META[k][0]} | " + " | ".join(" / ".join(fmt(cps(d, b)) for d in reps) for b in BS)
                   + " | " + " / ".join(str(d.get("load_s")) for d in reps) + " | " + ("; ".join(fails) or "none") + " |")
    L += raw + ["", "Val F1 (base version, pooled, `harness/score.py`) sources:", ""] + srcs
    notes = HERE / "NOTES_base.md"
    if notes.exists():
        L += ["", notes.read_text().strip()]
    (HERE / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
