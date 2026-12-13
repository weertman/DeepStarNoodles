"""Our published pipeline through the optimized, released inference package, in the common Predictor interface.

Same model and one pass per crop as harness/ours_predictor.py (hydra.pt + tracer.pt, invalid-seed threshold 0.6),
but executed by deepstarnoodles-inference 0.5.0.dev14 (commit 8885ead) with the package's fastest single-process
crop path, i.e. what `archive` / `serve-videos` run after StarSeg has cut the crop (README "Annotate videos";
docs/options.md "Fastest configuration"):

  --crop-batch-size 1  --hydra-output-mode minimal  --hydra-fp16-weights  --hydra-compile  --hydra-execution graph
  --gru-execution graph  --gru-check-interval 1  --gru-compile  --gru-graph-first-step  (--gpu-crops)

Hydra runs under float16 autocast (the package default; --hydra-fp32 is a rejected option) with its Conv/Linear
weights stored in float16, compiled by torch.compile (fixed kernel configs) and replayed from a CUDA graph. The
GRU tracer runs fixed walker slots from CUDA graphs captured per walker count, with a compiled step and device-side
peak/seed extraction. Crops are given (no StarSeg, no cropping); the crop's uint8 RGB pixels are uploaded and
scaled on the GPU with the package's own lookup (GpuCropPreparer at side == 512, which skips the resize; byte-
identical to HydraPredictor.preprocess_batch).

The package keeps crop batches at one (larger crop batches fail its output-parity gate), so predict() runs the
crops of a call one after another; `crop_batch_size` > 1 is available but is not the package's setting.

One-time work is done in __init__ so it is excluded from timing: Hydra compilation + graph capture on a synthetic
crop, and GRU graph capture (and step compilation) for walker counts 1..prewarm_walkers on synthetic inputs (graph
capture is otherwise lazy, at the first crop with each new walker count). Timings are in self.setup_report.

config: models (folder with hydra.pt, tracer.pt), invalid_seed_threshold (0.6), plus the switches below.
"""
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch


class Predictor:
    def __init__(self, device, models="MODELS", invalid_seed_threshold=0.6, crop_batch_size=1,
                 hydra_fp16_weights=True, hydra_compile=True, hydra_graph=True, hydra_fp32=False,
                 gru_execution="graph", gru_check_interval=1, gru_compile=True, gru_graph_first_step=True,
                 gpu_preprocess=True, cuda_blocking_sync=False, prewarm_walkers=80, allocator_limit_gib=None):
        t0 = time.perf_counter()
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", 0)
        self.setup_report = {"package": None}
        if cuda_blocking_sync:
            from deepstarnoodles_inference.cuda_sched import request_blocking_sync
            self.setup_report["cuda_blocking_sync"] = request_blocking_sync(self.device)
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
            if allocator_limit_gib:
                total = torch.cuda.get_device_properties(self.device).total_memory
                torch.cuda.set_per_process_memory_fraction(min(allocator_limit_gib * 1024**3 / total, 1.0), self.device)
        import deepstarnoodles_inference as dsni
        from deepstarnoodles_inference.hydra import HydraInferConfig, HydraPredictor, store_autocast_weights
        from deepstarnoodles_inference.noodle_tracer import load_noodle_tracer_checkpoint
        from deepstarnoodles_inference.noodle_tracer_fixed import trace_arms_noodle_batch_fixed_slots
        from deepstarnoodles_inference.hydra import predict_hydra_crops
        try:
            import importlib.metadata as md
            self.setup_report["package"] = md.version("deepstarnoodles-inference")
        except Exception:
            self.setup_report["package"] = getattr(dsni, "__version__", None)
        self._trace, self._hydra_crops = trace_arms_noodle_batch_fixed_slots, predict_hydra_crops
        self.crop_batch_size = int(crop_batch_size)
        self.gru_execution, self.gru_check_interval = gru_execution, int(gru_check_interval)
        models = Path(models)

        # Hydra: as benchmark.Cascade builds it.
        self.hydra = HydraPredictor(models / "hydra.pt", HydraInferConfig(device=str(self.device), amp=not hydra_fp32))
        if hydra_fp16_weights:
            store_autocast_weights(self.hydra.model)
        if hydra_compile:
            from deepstarnoodles_inference.gru_compile import compile_hydra
            compile_hydra(self.hydra)
        self.hydra_graph = None
        if hydra_graph:
            from deepstarnoodles_inference.hydra_graph import HydraGraph
            self.hydra_graph = HydraGraph(self.hydra)

        # Tracer: checkpoint parameters, invalid-seed threshold set as the dev14 manifests set it (0.6).
        self.tracer, params, _, _ = load_noodle_tracer_checkpoint(str(models / "tracer.pt"), device=str(self.device))
        self.setup_report["checkpoint_invalid_seed_threshold"] = params.invalid_seed_threshold
        self.params = replace(params, invalid_seed_threshold=float(invalid_seed_threshold))
        self.rollout = None
        if gru_execution == "graph":
            from deepstarnoodles_inference.noodle_tracer_graph import FixedSlotGraphRollout
            self.rollout = FixedSlotGraphRollout(self.tracer, self.params, steps_per_replay=self.gru_check_interval,
                                                 compile_step=gru_compile, graph_first_step=gru_graph_first_step)
        self.gpu_preprocess = bool(gpu_preprocess) and self.device.type == "cuda"
        if self.gpu_preprocess:   # GpuCropPreparer's uint8 -> float32 quotient table
            self._scale = torch.from_numpy(np.arange(256, dtype=np.float32) / 255.0).to(self.device)
        self.setup_report["load_s"] = round(time.perf_counter() - t0, 2)

        # One-time compilation and graph capture on synthetic inputs (excluded from timing).
        t1 = time.perf_counter()
        rng = np.random.default_rng(0)
        dummy = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        for _ in range(2):
            self.predict([dummy])
        self._sync()
        self.setup_report["hydra_compile_capture_s"] = round(time.perf_counter() - t1, 2)
        t2 = time.perf_counter()
        if self.rollout is not None and prewarm_walkers:
            self._prewarm_rollout(int(prewarm_walkers))
        self._sync()
        self.setup_report["gru_capture_s"] = round(time.perf_counter() - t2, 2)
        self.setup_report["gru_captures_after_prewarm"] = None if self.rollout is None else self.rollout.captures
        self.setup_report["warmup_total_s"] = round(time.perf_counter() - t1, 2)
        import json, sys
        print("ours_fast setup:", json.dumps(self.setup_report), file=sys.stderr, flush=True)

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def _prewarm_rollout(self, max_walkers):
        """Capture the per-walker-count GRU graphs (and compile the step) on synthetic walkers."""
        g = torch.Generator(device="cpu").manual_seed(0)
        raw = torch.randn((1, self.tracer.dense_channels, 512, 512), generator=g).to(self.device)
        img = torch.rand((1, 3, 512, 512), generator=g).to(self.device)
        pyramid = self.tracer.encode_rgb(img)
        for count in range(1, max_walkers + 1):
            positions = (torch.rand((count, 2), generator=g) * 400 + 56).to(self.device)
            seeds = torch.randn((count, self.params.embedding_dim), generator=g).to(self.device)
            idx = torch.zeros(count, dtype=torch.long, device=self.device)
            self.rollout.run(raw, pyramid, positions, idx, seeds, [(0, 0, count)])

    def _preprocess(self, crops):
        if not self.gpu_preprocess:
            return self.hydra.preprocess_batch(crops).to(self.device)
        x = torch.from_numpy(np.ascontiguousarray(np.stack(crops))).to(self.device)
        return self._scale[x.long()].permute(0, 3, 1, 2).contiguous()

    @torch.no_grad()
    def predict(self, images):
        out = []
        for i in range(0, len(images), self.crop_batch_size):
            crops = [np.asarray(im, dtype=np.uint8) for im in images[i:i + self.crop_batch_size]]
            x = self._preprocess(crops)
            raw, _ = self._hydra_crops(self.hydra, x, minimal=True, tracking=False, graph=self.hydra_graph)
            if self.gru_execution in ("fixed", "graph"):
                opts = {"graph_rollout": self.rollout, "device_peaks": True} if self.rollout is not None else {}
                decoded = self._trace(raw, x, self.tracer, self.params, check_interval=self.gru_check_interval, **opts)
            else:
                from deepstarnoodles_inference.noodle_tracer import trace_arms_noodle_batch
                decoded = trace_arms_noodle_batch(raw, x, self.tracer, self.params)
            out += [[np.asarray(a["polyline"], float) for a in arms] for arms in decoded]
        return out
