#!/usr/bin/env python3
"""Build bench/SUMMARY.md from the timing JSONs in bench/ (one per configuration and repeat: <config>__r<k>.json)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BS = ["1", "4", "8", "16", "32"]

# config -> (label, passes, val F1, F1 source)
META = {
    "ours__single_fp32": ("Ours, single pass, fp32 (reference code)", "single", 0.8012, "given (published pipeline, val)"),
    "ours__single_amp": ("Ours, single pass, fp16 Hydra (amp)", "single", None, "see bench/val_ours_amp_metrics.json"),
    "ours__tta8": ("Ours, 8 dihedral views", "multi (8 views)", 0.8194, "given (8-view TTA, val)"),
    "yolo_pose__config": ("YOLO26s-pose, frozen best", "multi (8 views)", 0.8132, "methods/yolo_pose/final/val_metrics.json"),
    "yolo_pose__config_single": ("YOLO26s-pose, single pass", "single", 0.7979, "methods/yolo_pose/final/val_metrics_single.json"),
    "keypoint_rcnn__config": ("Keypoint R-CNN, frozen best", "multi (4 views)", 0.8173, "methods/keypoint_rcnn/final/val_metrics.json"),
    "keypoint_rcnn__config_single": ("Keypoint R-CNN, single pass", "single", 0.8050, "methods/keypoint_rcnn/final/val_metrics_single.json"),
    "sleap__config": ("SLEAP top-down, frozen best", "multi (2 pipelines, 8-view CI TTA)", 0.7973, "methods/sleap/final/val_check/metrics.json"),
    "sleap__config_single": ("SLEAP top-down, single pass", "single", 0.7881, "methods/sleap/final/val_metrics_single.json"),
    "dlc__config": ("DeepLabCut DEKR-w32 (frozen best = single)", "single", 0.7929, "methods/dlc/final/val_metrics.json"),
    "armseg__config": ("Arm instance segmentation (YOLO-seg), frozen best", "multi (16 passes: 2 models, 4 flips, sizes 768+640 / 512+640)", 0.7968, "methods/armseg/final/val_metrics.json"),
    "armseg__config_single": ("Arm instance segmentation, single pass", "single", 0.7820, "methods/armseg/final/val_metrics_single.json"),
    "classical__config": ("Classical (CPU), frozen best", "single image pass, bag of 5 trace classifiers", 0.5627, "methods/classical/final/verify/val_metrics.json"),
    "classical__config_single": ("Classical (CPU), single model", "single", 0.5549, "methods/classical/final/val_metrics_single.json"),
}


def load():
    runs = {}
    for f in sorted(HERE.glob("*__r[0-9].json")):
        d = json.loads(f.read_text())
        runs.setdefault(d["config_name"], {})[d["repeat"]] = d
    return runs


def cps(d, b):
    e = d.get("by_batch", {}).get(b)
    if e is None:
        return "–"
    if "error" in e:
        return "fail"
    return f"{e['crops_per_s']:.2f}"


def best(d):
    v = [e["crops_per_s"] for e in d.get("by_batch", {}).values() if "crops_per_s" in e]
    return max(v) if v else None


def main():
    runs = load()
    amp = HERE / "val_ours_amp_metrics.json"
    if amp.exists():
        m = json.loads(amp.read_text())
        META["ours__single_amp"] = META["ours__single_amp"][:2] + (m["f1"], "bench/val_ours_amp_metrics.json (scored here)")
    order = [k for k in META if k in runs] + [k for k in runs if k not in META]
    L = ["# Common speed benchmark: arm tracing, val crops", "",
         "Pod pose-b, one NVIDIA RTX A5000 24 GB (driver 595.112.07), container CPU quota 7.65 CPUs (96 visible).",
         "Protocol: `harness/run_predictor.py --bench` unchanged (images decoded in RAM first; clock from the list of",
         "uint8 arrays to returned polylines, `torch.cuda.synchronize()` before stopping; 20 warm-up crops discarded),",
         "driven by `bench_wrap.py` which only adds peak-memory bookkeeping. GPU idle before every run (nvidia-smi saved",
         "in each JSON as `gpu_before`). Each configuration ran twice, in alternating order (r1 forward, r2 reversed).",
         "", "Crops/s are shown as `r1 / r2`. Best = highest crops/s over batch sizes (r1 / r2). Latency = per-crop",
         "wall time at batch 1. Peak memory = `torch.cuda.max_memory_allocated` over the whole run (max of r1, r2);",
         "nvidia-smi peak (whole device, sampled every 200 ms, includes CUDA context and allocator cache) in brackets.",
         "", "| configuration | passes | crops timed | b1 | b4 | b8 | b16 | b32 | best crops/s | b1 latency p50 / p90 (ms) | peak GPU mem MiB [smi] | val F1 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in order:
        r = runs[k]; label, passes, f1, _ = META.get(k, (k, "?", None, ""))
        reps = [r[i] for i in sorted(r)]
        cells = [" / ".join(cps(d, b) for d in reps) for b in BS]
        bst = " / ".join(f"{best(d):.2f}" if best(d) else "–" for d in reps)
        lat = " ; ".join(f"{d['by_batch']['1'].get('latency_ms_p50', '–')} / {d['by_batch']['1'].get('latency_ms_p90', '–')}"
                         if "1" in d.get("by_batch", {}) and "latency_ms_p50" in d["by_batch"]["1"] else "–" for d in reps)
        tp = [d.get("torch_peak_alloc_mb") for d in reps if d.get("torch_peak_alloc_mb")]
        sp = [d.get("smi_peak_mem_used_mib") for d in reps if d.get("smi_peak_mem_used_mib")]
        dev = reps[0].get("gpu", "")
        mem = ("CPU only" if dev == "cpu" else f"{max(tp):.0f}" if tp else "–") + (f" [{max(sp):.0f}]" if sp and dev != "cpu" else "")
        crops = "/".join(sorted({str(d.get("crops", "?")) for d in reps}))
        L.append(f"| {label} (`{k}`) | {passes} | {crops} | " + " | ".join(cells) + f" | {bst} | {lat} | {mem} | "
                 + (f"{f1:.4f}" if f1 is not None else "–") + " |")
    L += ["", "Val F1 sources:", ""]
    for k in order:
        if k in META:
            L.append(f"- `{k}`: {META[k][3]}")
    notes = HERE / "NOTES.md"
    if notes.exists():
        L += ["", notes.read_text().strip()]
    (HERE / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
